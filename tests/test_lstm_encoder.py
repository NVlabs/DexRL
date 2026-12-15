"""LSTMEncoderBlock: the stepped recurrence's contract.

The block steps ``torch.lstm_cell`` under a per-step reset mask instead of handing cuDNN the
window, so a training forward reads nothing on the host and issues a kernel sequence fixed by
the shapes alone — what CUDA-graph capture and torch.compile need. Pinned here together with
the numerics that must not change: parity with ``torch.nn.LSTM`` on an unbroken window, parity
between a masked window and the collector's step-and-reset rollout, the cuDNN module's
checkpoint keys, and in-place state updates during rollout.
"""
from __future__ import annotations

from typing import Callable

import pytest
import torch
import torch.nn as nn
from torch.testing import assert_close

from dex_rl.nn.blocks.encoders.lstm import LSTMEncoderBlock, LSTMEncoderConfig

OBS_DIM, UNITS = 6, 8

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _block(*, layers: int = 1, mlp_units=(), layer_norm: bool = False, before_mlp: bool = True,
           concat_input: bool = False, concat_output: bool = False) -> LSTMEncoderBlock:
    cfg = LSTMEncoderConfig(
        inputs={"x": "obs", "dones": "dones"}, outputs={"embedding": "emb"},
        predict_inputs={"x": "obs"}, input_dim=OBS_DIM, lstm_units=UNITS,
        mlp_units=list(mlp_units), lstm_layers=layers, activation="elu", layer_norm=layer_norm,
        before_mlp=before_mlp, concat_input=concat_input, concat_output=concat_output)
    return LSTMEncoderBlock(cfg)


def _reference_lstm(block: LSTMEncoderBlock) -> nn.LSTM:
    """cuDNN's module carrying the block's weights — loads by name, which is the checkpoint contract."""
    reference = nn.LSTM(block.lstm.input_dim, UNITS, block.lstm.num_layers, batch_first=True)
    reference.load_state_dict(block.lstm.state_dict())
    return reference.to(next(block.parameters()).device)


def _grads(params: list[nn.Parameter]) -> list[torch.Tensor]:
    grads = []
    for p in params:
        assert p.grad is not None, "every parameter receives a gradient in these tests"
        grads.append(p.grad.clone())
    return grads


def _count_host_reads(fn: Callable[[], None]) -> int:
    """Calls to the Tensor methods that pull a value to the host during ``fn``."""
    names = ("__bool__", "item", "tolist")
    count = 0

    def counting(original):
        def wrapper(self, *args, **kwargs):
            nonlocal count
            count += 1
            return original(self, *args, **kwargs)
        return wrapper

    originals = {name: getattr(torch.Tensor, name) for name in names}
    shadowed = {name: name in torch.Tensor.__dict__ for name in names}
    for name, original in originals.items():
        setattr(torch.Tensor, name, counting(original))
    try:
        fn()
    finally:
        for name, original in originals.items():
            if shadowed[name]:
                setattr(torch.Tensor, name, original)
            else:
                delattr(torch.Tensor, name)
    return count


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layers", [1, 2])
def test_an_unbroken_window_matches_nn_lstm(layers):
    torch.manual_seed(0)
    block = _block(layers=layers)
    reference = _reference_lstm(block)
    x = torch.randn(3, 5, OBS_DIM)
    state = (torch.randn(layers, 3, UNITS), torch.randn(layers, 3, UNITS))

    out, (h, c) = block.lstm(x, state, torch.zeros(3, 5, dtype=torch.bool))
    ref_out, (ref_h, ref_c) = reference(x, state)

    assert_close(out, ref_out)
    assert_close(h, ref_h)
    assert_close(c, ref_c)


@pytest.mark.parametrize("layers", [1, 2])
def test_a_masked_window_matches_a_per_step_masked_nn_lstm(layers):
    """CleanRL's reference: one cuDNN step per row, the state multiplied by ``1 - done`` first."""
    torch.manual_seed(1)
    block = _block(layers=layers)
    reference = _reference_lstm(block)
    B, T = 4, 7
    x = torch.randn(B, T, OBS_DIM)
    dones = torch.rand(B, T) < 0.3
    dones[0, 0] = True
    h = torch.randn(layers, B, UNITS)
    c = torch.randn(layers, B, UNITS)

    out, (h_out, c_out) = block.lstm(x, (h, c), dones)
    ref_outputs = []
    for t in range(T):
        keep = (1.0 - dones[:, t].float()).view(1, B, 1)
        step_out, (h, c) = reference(x[:, t:t + 1], (h * keep, c * keep))
        ref_outputs.append(step_out)

    assert_close(out, torch.cat(ref_outputs, dim=1))
    assert_close(h_out, h)
    assert_close(c_out, c)


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("layout", [
    dict(before_mlp=True, mlp_units=(16,), layer_norm=True, concat_output=True),
    dict(before_mlp=False, mlp_units=(16,), concat_input=True, concat_output=True),
])
def test_a_masked_window_matches_the_collectors_step_and_reset_rollout(layers, layout):
    """The invariant BPTT rests on: recomputing a window under its done mask reproduces the
    embeddings the rollout produced one step at a time with ``reset_state`` at the boundaries."""
    torch.manual_seed(2)
    block = _block(layers=layers, **layout)
    B, T = 4, 6
    x = torch.randn(B, T, OBS_DIM)
    dones = torch.rand(B, T) < 0.3
    dones[0, 0] = True
    dones[1] = False

    with torch.no_grad():
        block.predict({"obs": torch.randn(B, OBS_DIM)})  # some history before the window
    window_start = tuple(s.clone() for s in block.get_state())
    stepwise = []
    with torch.no_grad():
        for t in range(T):
            block.reset_state(dones[:, t])
            stepwise.append(block.predict({"obs": x[:, t]})["emb"])
    rollout_end = tuple(s.clone() for s in block.get_state())

    block.set_state(window_start)
    out = block.forward({"obs": x, "dones": dones})["emb"]

    assert_close(out, torch.stack(stepwise, dim=1))
    for trained, rolled in zip(block.get_state(), rollout_end):
        assert_close(trained, rolled)


# ---------------------------------------------------------------------------
# What capture and compile need
# ---------------------------------------------------------------------------

def test_a_training_forward_reads_nothing_on_the_host():
    block = _block(mlp_units=(16,), layer_norm=True)
    B, T = 8, 5
    dones = torch.rand(B, T) < 0.3
    assert dones.any(), "the window must hold boundaries for the check to mean anything"
    x = torch.randn(B, T, OBS_DIM)

    reads = _count_host_reads(
        lambda: block.forward({"obs": x, "dones": dones})["emb"].sum().backward())

    assert reads == 0


def test_a_training_forward_traces_without_graph_breaks():
    import torch._dynamo as dynamo

    block = _block(layers=2, mlp_units=(16,), layer_norm=True)
    B, T = 4, 3
    x = torch.randn(B, T, OBS_DIM)
    dones = torch.rand(B, T) < 0.3

    def training_forward(x, dones):
        block.set_state(block.init_state(B, x.device, x.dtype))
        return block.forward({"obs": x, "dones": dones})["emb"]

    # fullgraph=True raises on the first graph break; the eager backend keeps this a
    # dynamo-only check that runs without a GPU.
    try:
        compiled = torch.compile(training_forward, fullgraph=True, backend="eager")
        assert_close(compiled(x, dones), training_forward(x, dones))
    finally:
        dynamo.reset()


def test_predict_and_reset_keep_the_state_storage():
    """A captured rollout binds the state's addresses: the step writes in place, and so does
    the reset the collector runs between steps."""
    block = _block()
    B = 3
    with torch.no_grad():
        block.predict({"obs": torch.randn(B, OBS_DIM)})
    pointers = [s.data_ptr() for s in block.get_state()]

    with torch.no_grad():
        block.predict({"obs": torch.randn(B, OBS_DIM)})
    block.reset_state(torch.tensor([True, False, True]))

    assert [s.data_ptr() for s in block.get_state()] == pointers
    h, c = block.get_state()
    assert not h[:, 0].any() and not c[:, 0].any() and not h[:, 2].any()
    assert h[:, 1].any()


def test_a_training_forward_does_not_write_into_the_seeded_state():
    """Under grad the end state is rebound: the tensors a caller seeded with stay theirs."""
    block = _block()
    B, T = 3, 4
    seed = block.init_state(B, "cpu", torch.float32)
    block.set_state(seed)

    out = block.forward({"obs": torch.randn(B, T, OBS_DIM),
                         "dones": torch.zeros(B, T, dtype=torch.bool)})["emb"]
    h, c = block.get_state()

    assert not seed[0].any() and not seed[1].any()
    assert h.any() and not h.requires_grad and h.dtype == seed[0].dtype
    assert c.any() and not c.requires_grad
    out.sum().backward()


# ---------------------------------------------------------------------------
# Bus contract and checkpoint keys
# ---------------------------------------------------------------------------

def test_a_length_one_window_squeezes_the_time_axis():
    block = _block(mlp_units=(16,))
    B = 3
    flat = block.forward({"obs": torch.randn(B, OBS_DIM),
                          "dones": torch.zeros(B, dtype=torch.bool)})["emb"]
    one_step = block.forward({"obs": torch.randn(B, 1, OBS_DIM),
                              "dones": torch.zeros(B, 1, dtype=torch.bool)})["emb"]
    window = block.forward({"obs": torch.randn(B, 4, OBS_DIM),
                            "dones": torch.zeros(B, 4, dtype=torch.bool)})["emb"]

    assert flat.shape == (B, 16)
    assert one_step.shape == (B, 16)
    assert window.shape == (B, 4, 16)


@pytest.mark.parametrize("layout, width", [
    (dict(before_mlp=True, mlp_units=()), UNITS),
    (dict(before_mlp=True, mlp_units=(), concat_output=True), UNITS + OBS_DIM),
    (dict(before_mlp=True, mlp_units=(16,), concat_output=True), 16),
    (dict(before_mlp=False, mlp_units=(16,), concat_input=True), UNITS),
    (dict(before_mlp=False, mlp_units=(16,), concat_input=True, concat_output=True),
     UNITS + OBS_DIM),
])
def test_layouts_emit_the_documented_embedding_width(layout, width):
    block = _block(**layout)
    emb = block.forward({"obs": torch.randn(2, 3, OBS_DIM),
                         "dones": torch.zeros(2, 3, dtype=torch.bool)})["emb"]
    assert emb.shape == (2, 3, width)


def test_checkpoint_keys_are_those_of_the_cudnn_module():
    block = _block(layers=2, mlp_units=(16,), layer_norm=True)
    expected = {f"lstm.{name}_l{layer}" for layer in range(2)
                for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")}
    expected |= {"ln.weight", "ln.bias", "post_mlp.0.weight", "post_mlp.0.bias"}
    assert set(block.state_dict()) == expected

    mlp_first = _block(mlp_units=(16,), before_mlp=False, concat_input=True)
    assert {k for k in mlp_first.state_dict() if k.startswith("pre_mlp")} == {
        "pre_mlp.0.weight", "pre_mlp.0.bias"}


def test_a_seeded_build_draws_the_cudnn_modules_initial_weights():
    torch.manual_seed(3)
    block = _block(layers=2)
    torch.manual_seed(3)
    reference = nn.LSTM(OBS_DIM, UNITS, 2, batch_first=True)
    for name, param in reference.named_parameters():
        assert torch.equal(getattr(block.lstm, name), param), name


def test_a_cudnn_checkpoint_loads_into_the_block():
    """The direction a resume takes: a state dict written by the ``nn.LSTM`` block loads
    strictly into the new one, and the loaded weights compute what cuDNN computed."""
    torch.manual_seed(8)
    written = nn.LSTM(OBS_DIM, UNITS, 2, batch_first=True)
    block = _block(layers=2)
    block.load_state_dict({f"lstm.{k}": v for k, v in written.state_dict().items()}, strict=True)

    B, T = 3, 5
    x = torch.randn(B, T, OBS_DIM)
    block.set_state(block.init_state(B, "cpu", torch.float32))
    emb = block.forward({"obs": x, "dones": torch.zeros(B, T, dtype=torch.bool)})["emb"]
    expected, _ = written(x)
    assert_close(emb, expected)


def test_release_state_drops_the_state_and_the_next_step_starts_fresh():
    """dex-scale's teardown entry point: the state goes, so its memory can, and the next
    ``predict`` lazily initializes a zero state, as a freshly built block would."""
    block = _block()
    obs = torch.randn(3, OBS_DIM)
    with torch.no_grad():
        block.predict({"obs": obs})
        block.predict({"obs": obs})
    assert block.get_state()[0].any()

    block.release_state()
    assert block.get_state() is None

    fresh = _block()
    fresh.load_state_dict(block.state_dict())
    with torch.no_grad():
        out, expected = block.predict({"obs": obs})["emb"], fresh.predict({"obs": obs})["emb"]
    assert torch.equal(out, expected)


# ---------------------------------------------------------------------------
# Parity with the boundary-segmented implementation this replaced
# ---------------------------------------------------------------------------

def _segmented_lstm(lstm: nn.LSTM, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor,
                    dones: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The replaced core: one cuDNN call over the window when no env starts an episode,
    otherwise one call per segment between the steps at which any env does, the state
    zeroed for those envs at each boundary before the segment that starts there."""
    if not dones.any():
        out, (h, c) = lstm(x, (h, c))
        return out, h, c
    done_f = dones.float()
    boundaries = done_f.any(dim=0).nonzero(as_tuple=True)[0].tolist()
    chunks, start = [], 0
    for t in boundaries:
        if t > start:
            segment, (h, c) = lstm(x[:, start:t], (h, c))
            chunks.append(segment)
        keep = (1.0 - done_f[:, t]).view(1, -1, 1)
        h, c = h * keep, c * keep
        start = t
    if start < x.shape[1]:
        segment, (h, c) = lstm(x[:, start:], (h, c))
        chunks.append(segment)
    return torch.cat(chunks, dim=1), h, c


def _segmented_block_forward(block: LSTMEncoderBlock, x: torch.Tensor, dones: torch.Tensor,
                             lstm: nn.LSTM | None = None):
    """The replaced block forward with only the recurrence substituted: the block's own
    ``_pre_encode``, LayerNorm and MLP around the segmented cuDNN core (``lstm``, by default a
    fresh ``nn.LSTM`` carrying the block's weights), reading the block's state, with the
    flat-mode handling and the length-1 squeeze."""
    cfg = block.cfg
    if x.dim() == 2:
        x = x.unsqueeze(1)
    B, T, _ = x.shape
    lstm_in = block._pre_encode(x, B, T)
    h, c = block.get_state()
    out, h, c = _segmented_lstm(lstm or _reference_lstm(block), lstm_in, h, c, dones.view(B, T))
    emb = out if block.ln is None else block.ln(out)
    if cfg.concat_output:
        emb = torch.cat([emb, x], dim=-1)
    emb = block.post_mlp(emb)
    return (emb.squeeze(1) if T == 1 else emb), (h, c)


def _tolerance(device: str) -> dict:
    # cuDNN runs the reference in TF32 by default (torch.backends.cudnn.allow_tf32).
    return dict(rtol=1e-3, atol=1e-3) if device == "cuda" else {}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("layout", [
    dict(),
    dict(mlp_units=(16,), layer_norm=True, concat_output=True),
    dict(before_mlp=False, mlp_units=(16,), concat_input=True, concat_output=True),
])
@pytest.mark.parametrize("done_rate", [0.0, 0.3, 1.0])
def test_matches_the_boundary_segmented_implementation(device, layers, layout, done_rate):
    """Same weights, window, done mask and start state: the stepped block reproduces the
    embedding and the end state of the block it replaced. ``done_rate`` 0 takes the old
    single-call path, 1 puts a boundary at every step."""
    torch.manual_seed(4)
    block = _block(layers=layers, **layout).to(device)
    B, T = 5, 6
    x = torch.randn(B, T, OBS_DIM, device=device)
    dones = torch.rand(B, T, device=device) < done_rate
    start = (torch.randn(layers, B, UNITS, device=device),
             torch.randn(layers, B, UNITS, device=device))

    block.set_state(tuple(s.clone() for s in start))
    ref_emb, (ref_h, ref_c) = _segmented_block_forward(block, x, dones)
    block.set_state(tuple(s.clone() for s in start))
    emb = block.forward({"obs": x, "dones": dones})["emb"]
    h, c = block.get_state()

    assert_close(emb, ref_emb, **_tolerance(device))
    assert_close(h, ref_h, **_tolerance(device))
    assert_close(c, ref_c, **_tolerance(device))


@pytest.mark.parametrize("layers", [1, 2])
def test_the_gradients_match_the_boundary_segmented_implementation(layers):
    """The backward is the one thing the forward parity above cannot see: the same loss on the
    same window gives the same gradient on every LSTM weight (cuDNN's segmented backward against
    the stepped cells) and on the MLPs and LayerNorm around them."""
    torch.manual_seed(6)
    block = _block(layers=layers, mlp_units=(16,), layer_norm=True, before_mlp=False,
                   concat_input=True)
    reference = _reference_lstm(block)
    B, T = 5, 6
    x = torch.randn(B, T, OBS_DIM)
    dones = torch.rand(B, T) < 0.3
    start = (torch.randn(layers, B, UNITS), torch.randn(layers, B, UNITS))

    block.set_state(tuple(s.clone() for s in start))
    ref_emb, _ = _segmented_block_forward(block, x, dones, lstm=reference)
    ref_emb.square().sum().backward()
    ref_lstm_grads = {name: p.grad.clone() for name, p in reference.named_parameters()}
    around = [p for name, p in block.named_parameters() if not name.startswith("lstm.")]
    ref_around_grads = _grads(around)

    block.zero_grad()
    block.set_state(tuple(s.clone() for s in start))
    block.forward({"obs": x, "dones": dones})["emb"].square().sum().backward()

    for name, p in block.lstm.named_parameters():
        assert_close(p.grad, ref_lstm_grads[name], msg=lambda m, n=name: f"{n}: {m}")
    for grad, expected in zip(_grads(around), ref_around_grads):
        assert_close(grad, expected)


@pytest.mark.parametrize("dones_dtype", [torch.bool, torch.float32])
def test_matches_the_boundary_segmented_implementation_in_flat_mode(dones_dtype):
    """seq_length=1: a ``(B, D)`` step with ``(B,)`` dones, bool or float as the buffers hand
    them over, which the replaced block viewed as one ``(B, 1)`` window."""
    torch.manual_seed(5)
    block = _block(mlp_units=(16,), layer_norm=True)
    B = 6
    x = torch.randn(B, OBS_DIM)
    dones = torch.tensor([1, 0, 1, 0, 0, 1], dtype=dones_dtype)
    start = (torch.randn(1, B, UNITS), torch.randn(1, B, UNITS))

    block.set_state(tuple(s.clone() for s in start))
    ref_emb, (ref_h, ref_c) = _segmented_block_forward(block, x, dones)
    block.set_state(tuple(s.clone() for s in start))
    emb = block.forward({"obs": x, "dones": dones})["emb"]
    h, c = block.get_state()

    assert emb.shape == (B, 16)
    assert_close(emb, ref_emb)
    assert_close(h, ref_h)
    assert_close(c, ref_c)


# ---------------------------------------------------------------------------
# On a GPU: the fused per-layer path against the stepped loop
# ---------------------------------------------------------------------------

class _fp32_matmul:
    """TF32 off for the duration: the parity below is between two fp32 computations."""

    def __enter__(self):
        self._saved = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32 = self._saved


def _run_lstm(block: LSTMEncoderBlock, path: Callable, x: torch.Tensor, h0: torch.Tensor,
              c0: torch.Tensor, dones: torch.Tensor | None):
    """One forward + backward through ``path`` (``_forward_fused`` or ``_forward_stepped``) on
    fresh leaves; returns outputs, end states, the leaves' gradients and every LSTM parameter's."""
    block.zero_grad(set_to_none=True)
    leaves = [t.detach().clone().requires_grad_() for t in (x, h0, c0)]
    out, (h, c) = path(*leaves, dones)
    (out.square().sum() + h.sum() + c.square().sum()).backward()
    return (out, h, c, *(leaf.grad for leaf in leaves),
            [p.grad.clone() for p in block.lstm.parameters()])


@requires_cuda
@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("T", [1, 7])
def test_the_fused_cuda_layer_matches_the_stepped_loop(layers, masked, T):
    """Same weights, window, mask and start state: the fused per-layer path returns what the
    per-step loop returns -- outputs, end states, the gradients on the input, the start state and
    every parameter -- to 1e-6 in fp32 (the same kernels see the same inputs, so bitwise is the
    expectation; the tolerance covers the window-wide input GEMM). ``T = 1`` is the DAgger student's
    flat mode, where the window output is a view of the end state. A 1 % weight perturbation is
    the control that the comparison can fail."""
    with _fp32_matmul():
        torch.manual_seed(9)
        block = _block(layers=layers).cuda()
        B = 5
        x = torch.randn(B, T, OBS_DIM, device="cuda")
        h0, c0 = (torch.randn(layers, B, UNITS, device="cuda") for _ in range(2))
        dones = (torch.rand(B, T, device="cuda") < 0.3) if masked else None

        reference = _run_lstm(block, block.lstm._forward_stepped, x, h0, c0, dones)
        fused = _run_lstm(block, block.lstm._forward_fused, x, h0, c0, dones)
        names = ("out", "h_end", "c_end", "d_x", "d_h0", "d_c0")
        for name, got, want in zip(names, fused[:6], reference[:6]):
            assert_close(got, want, atol=1e-6, rtol=1e-6, msg=lambda m, n=name: f"{n}: {m}")
        for (pname, _), got, want in zip(block.lstm.named_parameters(), fused[6], reference[6]):
            assert_close(got, want, atol=1e-6, rtol=1e-6, msg=lambda m, n=pname: f"grad {n}: {m}")

        with torch.no_grad():
            block.lstm.weight_hh_l0.mul_(1.01)
        perturbed = _run_lstm(block, block.lstm._forward_fused, x, h0, c0, dones)
        assert (perturbed[0] - reference[0]).abs().max() > 1e-4, "the control did not move the output"


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_fused_cuda_layer_follows_the_autocast_dtype(dtype):
    """Under autocast the fused path computes and returns in the autocast dtype, as
    ``torch.lstm_cell`` does, agrees with the stepped loop under the same autocast within
    autocast's own error, and its parameter gradients stay in the parameters' dtype."""
    torch.manual_seed(10)
    block = _block(layers=2).cuda()
    B, T = 6, 5
    x = torch.randn(B, T, OBS_DIM, device="cuda")
    h0, c0 = (torch.randn(2, B, UNITS, device="cuda") for _ in range(2))
    dones = torch.rand(B, T, device="cuda") < 0.3

    def run(path):
        block.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            out, (h, c) = path(x, h0, c0, dones)
        assert out.dtype == h.dtype == c.dtype == dtype
        out.float().square().sum().backward()
        grads = [p.grad.clone() for p in block.lstm.parameters()]
        assert all(g.dtype == torch.float32 for g in grads)
        return out.float(), h.float(), c.float(), grads

    reference, fused = run(block.lstm._forward_stepped), run(block.lstm._forward_fused)
    tol = dict(atol=2e-2, rtol=2e-2)
    for got, want in zip(fused[:3], reference[:3]):
        assert_close(got, want, **tol)
    for got, want in zip(fused[3], reference[3]):
        assert_close(got, want, **tol)


@requires_cuda
def test_a_no_grad_window_forward_on_cuda_stages_no_backward_buffers():
    """Without gradients the block takes the stepped loop, which keeps nothing per step; the
    Function would stage its per-step workspaces for a backward nobody can run. Pinned on the
    peak allocation of one window forward: below the workspaces alone (``4 * T * B * U`` floats)."""
    block = _block().cuda()
    B, T = 256, 16
    x = torch.randn(B, T, OBS_DIM, device="cuda")
    dones = torch.rand(B, T, device="cuda") < 0.3
    block.set_state(block.init_state(B, "cuda", torch.float32))
    with torch.no_grad():
        block.forward({"obs": x, "dones": dones})          # cuBLAS takes its workspace on first use
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = block.forward({"obs": x, "dones": dones})["emb"]
    peak = torch.cuda.max_memory_allocated() - before
    assert out.grad_fn is None
    assert peak < 4 * T * B * UNITS * x.element_size(), peak


@requires_cuda
def test_the_fused_cuda_layer_keeps_five_tensors_per_step_for_the_backward():
    """What autograd holds between forward and backward, in bytes of unique storages: the fused
    path keeps the gate workspace (4U) and the cell state (U) per step and layer, plus each layer's
    output, input, weights and start state; the stepped loop keeps more than twice as much."""
    torch.manual_seed(11)
    layers, B, T = 2, 8, 6
    block = _block(layers=layers).cuda()
    x = torch.randn(B, T, OBS_DIM, device="cuda", requires_grad=True)
    h0, c0 = (torch.randn(layers, B, UNITS, device="cuda") for _ in range(2))
    dones = torch.rand(B, T, device="cuda") < 0.3

    def saved_bytes(path) -> int:
        storages: dict[int, int] = {}

        def pack(t):
            storages[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            path(x, h0, c0, dones)
        return sum(storages.values())

    fused, loop = saved_bytes(block.lstm._forward_fused), saved_bytes(block.lstm._forward_stepped)
    element = x.element_size()
    per_step = layers * T * 5 * B * UNITS * element                  # workspace (4U) + cell (U)
    outputs = layers * B * T * UNITS * element                        # each layer's output buffer
    fixed = (x.numel() + 2 * h0.numel() + dones.numel()) * element    # input, start states, mask
    fixed += sum(p.numel() for p in block.lstm.parameters()) * element
    assert fused <= per_step + outputs + fixed, (fused, per_step, outputs, fixed)
    assert fused * 2 < loop, (fused, loop)


# ---------------------------------------------------------------------------
# On a GPU: the properties themselves
# ---------------------------------------------------------------------------

@requires_cuda
def test_a_training_step_replays_from_a_cuda_graph():
    torch.manual_seed(0)
    block = _block(layers=2, mlp_units=(16,), layer_norm=True).cuda()
    B, T = 8, 4
    x = torch.randn(B, T, OBS_DIM, device="cuda")
    dones = torch.rand(B, T, device="cuda") < 0.3
    params = list(block.parameters())

    def step() -> torch.Tensor:
        for p in params:
            if p.grad is not None:
                p.grad.zero_()
        block.set_state(block.init_state(B, x.device, x.dtype))
        loss = block.forward({"obs": x, "dones": dones})["emb"].square().mean()
        loss.backward()
        return loss

    # Detached: a live grad_fn would keep this step's autograd nodes alive — the parameters'
    # AccumulateGrad nodes among them, created on the default stream — and the captured
    # backward would then accumulate on that stream, which capture forbids.
    eager_loss = step().detach().clone()
    eager_grads = _grads(params)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_loss = step()

    graph.replay()
    torch.cuda.synchronize()

    assert_close(captured_loss, eager_loss)
    for replayed, eager in zip(_grads(params), eager_grads):
        assert_close(replayed, eager)


@requires_cuda
def test_inductor_compiles_the_training_forward():
    import torch._dynamo as dynamo

    torch.manual_seed(0)
    block = _block(layers=2, mlp_units=(16,), layer_norm=True).cuda()
    B, T = 8, 4
    x = torch.randn(B, T, OBS_DIM, device="cuda")
    dones = torch.rand(B, T, device="cuda") < 0.3

    def training_forward(x, dones):
        block.set_state(block.init_state(B, x.device, x.dtype))
        return block.forward({"obs": x, "dones": dones})["emb"]

    try:
        compiled = torch.compile(training_forward, mode="default", fullgraph=True)
        assert_close(compiled(x, dones), training_forward(x, dones), rtol=1e-3, atol=1e-3)
    finally:
        dynamo.reset()
