"""LSTM encoder StatefulBlock.

Two layouts via ``cfg.before_mlp``: True puts LSTM before the MLP
(rl_games default); False runs MLP first. Optional ``concat_input`` /
``concat_output`` re-inject obs around the LSTM.

Bus inputs ``{"x": obs_key, "dones": dones_key (optional)}``; output
``{"embedding": out_key}``. Always sequence-mode ``(B, T, D)``; 2-D
inputs are treated as T=1. ``dones[b, t]`` marks ``x[b, t]`` as the first
observation of a new episode: the state is zeroed before that step (CleanRL's
convention). ``predict`` ignores ``dones`` and uses the block's live state.

State is ``(h, c)`` of shape ``(layers, N, units)`` with batch dim 1
(``_state_batch_dim``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.autograd.function import once_differentiable

from dex_rl.nn.blocks.encoders.base import EncoderBlock
from neural_blocks import BlockConfig, StatefulBlock, register_block, resolve_activation


@dataclass
class LSTMEncoderConfig(BlockConfig):
    """Config for :class:`LSTMEncoderBlock`."""

    input_dim: int
    lstm_units: int
    mlp_units: List[int]
    lstm_layers: int
    activation: str
    layer_norm: bool
    before_mlp: bool
    concat_input: bool
    concat_output: bool


def _build_mlp(in_dim: int, hidden_dims: List[int],
               activation: type) -> Tuple[nn.Module, int]:
    """Build a simple MLP. Returns ``(module, output_dim)``.

    ``(nn.Identity, in_dim)`` when ``hidden_dims`` is empty.
    """
    if not hidden_dims:
        return nn.Identity(), in_dim
    layers: list = []
    dim = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(dim, h))
        layers.append(activation())
        dim = h
    return nn.Sequential(*layers), dim


class _FusedLSTMLayer(torch.autograd.Function):
    """One LSTM layer over a window on CUDA, keeping for the backward only what its backward reads.

    The forward runs the kernels ``torch.lstm_cell`` runs -- the input GEMM (once, over the whole
    window), the hidden GEMM and ``_thnn_fused_lstm_cell`` per step -- so the numbers are torch's.
    What changes is what autograd holds until the backward: the gate workspace and the cell state
    of each step (five ``(B, U)`` tensors per step) plus the layer's output, against the fifteen
    ``torch.lstm_cell``'s own derivative keeps (both gate GEMM outputs, both masked states and the
    cell state as well, for a double backward nothing here takes). The masked states the backward
    needs are rebuilt from the output buffer and the saved cells, and the weight gradients
    accumulate step by step in place, so the backward holds no window-sized buffer of its own.

    Under an enabled autocast every operand is cast to the autocast dtype once and the outputs
    carry it, as ``torch.lstm_cell`` does under autocast; the weight gradients accumulate in the
    parameters' dtype. A reset mask (``dones``) is optional; the parameters are always biased.

    ``aten._thnn_fused_lstm_cell`` and ``aten._thnn_fused_lstm_cell_backward_impl`` are private
    torch operators -- the second exists for torch's own derivative formula -- and their argument
    order and return arity are what torch 2.7.0 and 2.11.0 (the CI image) expose; the parity test
    against the stepped loop is what would fail, loudly, if a torch bump moved them.
    """

    @staticmethod
    def forward(ctx, x: Tensor, h0: Tensor, c0: Tensor, w_ih: Tensor, w_hh: Tensor, b_ih: Tensor,
                b_hh: Tensor, dones: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        enabled = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda") if enabled else x.dtype
        ctx.x_dtype, ctx.state_dtype, ctx.param_dtype = x.dtype, h0.dtype, w_ih.dtype
        with torch.autocast("cuda", enabled=False):
            x, h, c = x.to(dtype), h0.to(dtype), c0.to(dtype)
            w_ih, w_hh, b_ih, b_hh = (p.to(dtype) for p in (w_ih, w_hh, b_ih, b_hh))
            B, T, _ = x.shape
            keep = None if dones is None else 1.0 - dones.to(dtype)                # (B, T)
            igates = torch.matmul(x.transpose(0, 1), w_ih.t())                      # (T, B, 4U)
            out = None if T == 1 else x.new_empty(B, T, h.shape[1])                 # one step: a view of h
            workspaces, cells = [], []
            for t in range(T):
                if keep is not None:
                    k = keep[:, t].unsqueeze(-1)
                    h, c = h * k, c * k
                hgates = torch.mm(h, w_hh.t())
                h, c, ws = torch.ops.aten._thnn_fused_lstm_cell(igates[t], hgates, c, b_ih, b_hh)
                if out is not None:
                    out[:, t] = h
                workspaces.append(ws)
                cells.append(c)
            if out is None:
                out = h.unsqueeze(1)
        ctx.steps, ctx.masked = T, keep is not None
        ctx.save_for_backward(x, h0.to(dtype), c0.to(dtype), w_ih, w_hh, out,
                              *(() if keep is None else (keep,)), *workspaces, *cells)
        return out, h, c

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor, grad_h: Tensor, grad_c: Tensor):
        T = ctx.steps
        saved = ctx.saved_tensors                       # sliced, not popped: dynamo traces the backward too
        x, h0, c0, w_ih, w_hh, out = saved[:6]
        keep = saved[6] if ctx.masked else None
        first = 7 if ctx.masked else 6
        workspaces, cells = saved[first:first + T], saved[first + T:]
        need_x, need_h0, need_c0 = ctx.needs_input_grad[:3]
        same = out.dtype == ctx.param_dtype
        d_w_ih = torch.zeros(w_ih.shape, dtype=ctx.param_dtype, device=w_ih.device)
        d_w_hh = torch.zeros(w_hh.shape, dtype=ctx.param_dtype, device=w_hh.device)
        d_b = torch.zeros(w_ih.shape[0], dtype=ctx.param_dtype, device=w_ih.device)
        d_x: list[Tensor] = []
        # What reaches h_T and c_T through the end state: zeros when nothing read them, since
        # autograd materializes the gradient of every output (the default).
        g_h, g_c = grad_h, grad_c
        k_ahead = None                                  # the mask the step ahead applied to this step's state
        for t in reversed(range(T)):
            g_hy = grad_out[:, t] + g_h if k_ahead is None else torch.addcmul(grad_out[:, t], g_h, k_ahead)
            h_prev = out[:, t - 1] if t > 0 else h0
            c_prev = cells[t - 1] if t > 0 else c0
            k = None if keep is None else keep[:, t].unsqueeze(-1)
            if k is not None:
                h_prev, c_prev = h_prev * k, c_prev * k
            g_gates, g_cx, g_bias = torch.ops.aten._thnn_fused_lstm_cell_backward_impl(
                g_hy, g_c, c_prev, cells[t], workspaces[t], True)
            if same:
                d_w_ih.addmm_(g_gates.t(), x[:, t])
                d_w_hh.addmm_(g_gates.t(), h_prev)
            else:                                       # products in the autocast dtype, sums in the parameters'
                d_w_ih.add_(torch.mm(g_gates.t(), x[:, t]))
                d_w_hh.add_(torch.mm(g_gates.t(), h_prev))
            d_b.add_(g_bias)
            if need_x:
                d_x.append(torch.mm(g_gates, w_ih))
            # What reaches the state before this step: for the start state only when it needs it
            # (autograd skips these too; at one step they are a third of the backward).
            g_h = torch.mm(g_gates, w_hh) if t > 0 or need_h0 else None
            g_c = g_cx * k if k is not None and (t > 0 or need_c0) else g_cx
            k_ahead = k                                 # g_h takes its mask in the next step's add
        if k_ahead is not None and g_h is not None:
            g_h = g_h * k_ahead
        return (torch.stack(d_x[::-1], dim=1).to(ctx.x_dtype) if need_x else None,
                g_h.to(ctx.state_dtype) if need_h0 else None,
                g_c.to(ctx.state_dtype) if need_c0 else None,
                d_w_ih, d_w_hh, d_b, d_b.clone(), None)


class SteppedLSTM(nn.Module):
    """Multi-layer LSTM stepped with ``torch.lstm_cell`` under a per-step reset mask.

    Parameters carry ``torch.nn.LSTM``'s names (``weight_ih_l{k}``, ``weight_hh_l{k}``,
    ``bias_ih_l{k}``, ``bias_hh_l{k}``) and its initialization, so checkpoints written by the
    cuDNN module load unchanged.

    The recurrence is stepped rather than handed to cuDNN as one sequence because the reset mask
    makes the state entering step ``t`` a function of ``dones[:, t]``, which the sequence call
    cannot express. Segmenting the window at the episode boundaries instead needs their positions
    on the host — a synchronization — and issues a kernel sequence that changes with the data, so
    neither a CUDA graph nor torch.compile can hold it. Stepping fixes the kernel sequence by the
    shapes alone: no host reads, a capturable forward and backward, and a trace without graph
    breaks. Dynamo traces an ``nn.LSTM`` only under the process-global private flag
    ``torch._dynamo.config.allow_rnn``, and a per-step masked ``nn.LSTM`` would then issue T
    length-1 cuDNN calls, each slower than one fused cell step. Per step and layer the cost is two
    GEMMs and one fused gate kernel, the work cuDNN does internally. On CUDA each layer runs as
    one :class:`_FusedLSTMLayer` over the window, which keeps for the backward five ``(B, U)``
    tensors per step (the gate workspace and the cell state) and, over a window, less than half of
    what the stepped ``torch.lstm_cell`` loop saves -- the per-step budget and that ratio are what
    ``test_the_fused_cuda_layer_keeps_five_tensors_per_step_for_the_backward`` asserts; cuDNN's
    own workspace is not observable from here. On CPU, where the fused cell kernel does not exist,
    the cells step one by one through ``torch.lstm_cell``.

    The state a caller seeds with ``set_state`` is rebound, not copied into (``StatefulBlock``),
    so a training step recorded as a CUDA graph keeps reading the storage it recorded: a captured
    step must seed by ``copy_`` into that storage until the block owns it.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        # nn.LSTM.reset_parameters: every weight and bias uniform in +-1/sqrt(hidden), drawn in
        # registration order, so a seeded build matches the cuDNN module's numbers.
        bound = 1.0 / math.sqrt(hidden_dim)
        for layer in range(num_layers):
            layer_in = input_dim if layer == 0 else hidden_dim
            shapes = {"weight_ih": (4 * hidden_dim, layer_in), "weight_hh": (4 * hidden_dim, hidden_dim),
                      "bias_ih": (4 * hidden_dim,), "bias_hh": (4 * hidden_dim,)}
            for name, shape in shapes.items():
                self.register_parameter(
                    f"{name}_l{layer}", nn.Parameter(torch.empty(shape).uniform_(-bound, bound)))

    def extra_repr(self) -> str:
        return f"{self.input_dim}, {self.hidden_dim}, num_layers={self.num_layers}"

    def _layer_weights(self, layer: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (getattr(self, f"weight_ih_l{layer}"), getattr(self, f"weight_hh_l{layer}"),
                getattr(self, f"bias_ih_l{layer}"), getattr(self, f"bias_hh_l{layer}"))

    def forward(self, x: Tensor, state: tuple[Tensor, Tensor],
                dones: Tensor | None = None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Run the window ``x`` ``(B, T, D)`` from ``state = (h, c)``, each ``(layers, B, U)``.

        ``dones`` ``(B, T)`` zeroes an env's state before the steps it flags. Returns the top
        layer's outputs ``(B, T, U)`` and the state after the last step.
        """
        h, c = state
        # The device, the grad mode and the tracer pick the path, never the data, so a recorded
        # step replays the path it recorded. Without gradients (the rollout step, a target
        # pre-pass) the loop keeps nothing per step, where the Function would still stage its
        # backward buffers. Inductor gets the loop as written: its partitioner chooses what to save
        # and what to recompute for the backward, where the Function always stages its five tensors
        # per step, so the compiled path is left to the compiler.
        if x.is_cuda and torch.is_grad_enabled() and not torch.compiler.is_compiling():
            return self._forward_fused(x, h, c, dones)
        return self._forward_stepped(x, h, c, dones)

    def _forward_fused(self, x: Tensor, h: Tensor, c: Tensor,
                       dones: Tensor | None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Eager CUDA with gradients: one :class:`_FusedLSTMLayer` per layer over the whole window."""
        hidden, cell = [], []
        layer_in = x
        for layer in range(self.num_layers):
            layer_in, h_l, c_l = _FusedLSTMLayer.apply(layer_in, h[layer], c[layer],
                                                       *self._layer_weights(layer), dones)
            hidden.append(h_l)
            cell.append(c_l)
        return layer_in, (torch.stack(hidden), torch.stack(cell))

    def _forward_stepped(self, x: Tensor, h: Tensor, c: Tensor,
                         dones: Tensor | None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """The cells one step at a time through ``torch.lstm_cell``: the CPU path, the no-grad
        path, what ``torch.compile`` traces, and on CUDA the reference the fused layer is tested
        against."""
        hidden, cell = list(h.unbind(0)), list(c.unbind(0))
        weights = [self._layer_weights(layer) for layer in range(self.num_layers)]
        outputs = []
        for t in range(x.shape[1]):
            keep = None if dones is None else (1.0 - dones[:, t].to(hidden[0].dtype)).unsqueeze(-1)
            layer_in = x[:, t]
            for layer in range(self.num_layers):
                h_l, c_l = hidden[layer], cell[layer]
                if keep is not None:
                    h_l, c_l = h_l * keep, c_l * keep
                hidden[layer], cell[layer] = torch.lstm_cell(layer_in, (h_l, c_l), *weights[layer])
                layer_in = hidden[layer]
            outputs.append(layer_in)
        return torch.stack(outputs, dim=1), (torch.stack(hidden), torch.stack(cell))


@register_block
class LSTMEncoderBlock(StatefulBlock, EncoderBlock):
    """LSTM encoder Block.

    Always operates batch-first: input ``(B, T, D)``, output ``(B, T, emb_dim)``.
    """

    config_cls = LSTMEncoderConfig
    # LSTM state is (layers, B, units) -- batch at dim 1.
    _state_batch_dim: int = 1

    def __init__(self, cfg: LSTMEncoderConfig) -> None:
        super().__init__(cfg)
        activation = resolve_activation(cfg.activation)

        self._lstm_units = cfg.lstm_units
        self._lstm_layers = cfg.lstm_layers
        self._before_mlp = cfg.before_mlp
        # ``concat_input`` only applies when ``before_mlp=False``.
        self._concat_input = cfg.concat_input and not cfg.before_mlp
        self._concat_output = cfg.concat_output
        self._input_dim = cfg.input_dim

        if cfg.before_mlp:
            # obs -> LSTM -> [LN] -> [cat(out, obs)] -> post_mlp -> embedding
            self.pre_mlp = nn.Identity()
            self.lstm = SteppedLSTM(cfg.input_dim, cfg.lstm_units, cfg.lstm_layers)
            self.ln = nn.LayerNorm(cfg.lstm_units) if cfg.layer_norm else None
            mlp_in = (cfg.lstm_units + cfg.input_dim
                      if cfg.concat_output else cfg.lstm_units)
            self.post_mlp, _ = _build_mlp(
                mlp_in, cfg.mlp_units, activation,
            )
        else:
            # obs -> pre_mlp -> [cat obs] -> LSTM -> [LN] ->
            #   [cat(out, obs)] -> embedding
            self.pre_mlp, pre_out_dim = _build_mlp(
                cfg.input_dim, cfg.mlp_units, activation,
            )
            lstm_in = (pre_out_dim + cfg.input_dim
                       if self._concat_input else pre_out_dim)
            self.lstm = SteppedLSTM(lstm_in, cfg.lstm_units, cfg.lstm_layers)
            self.ln = nn.LayerNorm(cfg.lstm_units) if cfg.layer_norm else None
            self.post_mlp = nn.Identity()
    # ------------------------------------------------------------------
    # State lifecycle (StatefulBlock)
    # ------------------------------------------------------------------

    def init_state(self, batch_size: int, device, dtype) -> Tuple[Tensor, Tensor]:
        h = torch.zeros(self._lstm_layers, batch_size, self._lstm_units,
                        device=device, dtype=dtype)
        c = torch.zeros_like(h)
        return (h, c)

    def reset_state(self, dones: Tensor) -> None:
        """Zero ``(h, c)`` for finished envs in place, so a captured rollout keeps replaying
        against the storage it recorded (the base class rebinds to fresh tensors).

        In place whatever the grad mode: state seeded through ``ComposedPolicy.load_rnn_state``
        may alias the batch's ``_rnn_*`` snapshot (one layer permutes to a view), and a reset
        would zero that column -- no caller resets between seeding and the window's forward. A
        state that ``requires_grad`` raises here where the base class's out-of-place
        ``masked_fill`` did not; training callers seed detached tensors.
        """
        if self._state is None:
            return
        view_shape = [1] * self._state[0].dim()
        view_shape[self._state_batch_dim] = -1
        finished = dones.bool().view(view_shape)
        for state in self._state:
            state.masked_fill_(finished, 0.0)

    def release_state(self) -> None:
        """Drop the (h, c) hidden state so GPU memory can be reclaimed.

        ``StatefulBlock._state`` is a plain Python attr (not a registered
        buffer), so a generic param/buffer purge won't free it. Long-lived
        dex_scale workers tearing down a rollout call this between scripts
        to release ~num_envs · lstm_units · lstm_layers · 8B per LSTM.
        Promote to ``StatefulBlock`` upstream if more recurrent block
        types are added.
        """
        self._state = None

    # ------------------------------------------------------------------
    # Forward — always (B, T, D) batch-first; 2D input treated as T=1.
    # ------------------------------------------------------------------

    def _forward_impl(self, x: Tensor, dones: Optional[Tensor] = None) -> Dict[str, Tensor]:
        return {"embedding": self._encode(x.float(), dones)}

    def _predict_impl(self, x: Tensor) -> Dict[str, Tensor]:
        return {"embedding": self._encode(x.float(), dones=None)}

    def _encode(self, x: Tensor, dones: Optional[Tensor]) -> Tensor:
        """Unified encode: batch-first ``(B, T, D)`` throughout.

        ``x``: ``(B, T, D)`` or ``(B, D)`` (treated as T=1).
        Returns ``(B, T, embedding_dim)`` and updates ``self._state``.
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)   # (B, D) → (B, 1, D)
        B, T, _ = x.shape
        h, c = self._state

        lstm_in = self._pre_encode(x, B, T)  # (B, T, lstm_in)

        # A flat (B,) dones arises when seq_length=1; the core wants (B, T).
        dones_2d = None if dones is None else dones.view(B, T)
        out, (h_new, c_new) = self.lstm(lstm_in, (h, c), dones_2d)  # (B, T, lstm_units)

        # Update state: in-place under no-grad (rollout efficiency), clone under grad.
        if not torch.is_grad_enabled():
            h.copy_(h_new.detach().float())
            c.copy_(c_new.detach().float())
        else:
            self._state = (h_new.detach().clone().float(),
                           c_new.detach().clone().float())

        # out: (B, T, lstm_units) — batch-first
        emb = out
        if self.ln is not None:
            emb = self.ln(emb)
        if self._concat_output:
            emb = torch.cat([emb, x], dim=-1)  # (B, T, lstm_units + input_dim)
        emb = self.post_mlp(emb)               # (B, T, output_dim)
        if T == 1:
            emb = emb.squeeze(1)               # (B, output_dim) — step mode
        return emb

    def _pre_encode(self, x: Tensor, B: int, T: int) -> Tensor:
        """Apply pre-LSTM transform. Returns ``(B, T, lstm_in)``."""
        if self._before_mlp:
            return x
        x_flat = x.reshape(B * T, -1)
        pre_flat = self.pre_mlp(x_flat)
        if self._concat_input:
            return torch.cat([pre_flat, x_flat], dim=-1).reshape(B, T, -1)
        return pre_flat.reshape(B, T, -1)
