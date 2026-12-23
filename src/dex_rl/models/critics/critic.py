"""Standalone critic for asymmetric actor-critic.

HAS-A a :class:`~neural_blocks.BlockGraph` (``self.net``), mirroring
``ComposedPolicy``. Owns its optimizer, obs normalizer, minibatch schedule and
recurrent state; PPO/DAgger call ``estimate`` at rollout and run its update
through the algorithm's StepRunner (``Algorithm._critic_epochs``).

DDP wraps the inner ``self.net``; training runs through ``self.net(bus)``
so DDP's gradient-sync hooks fire. (As a ``BlockGraph`` subclass it called
``self.forward`` directly, bypassing ``__call__`` → no cross-rank sync →
divergent critics.) ``self.graph`` is the bare module for IPC/checkpoint.
"""
import warnings
from dataclasses import replace
from typing import Any, Dict, Iterator, Optional, Tuple

import torch
from torch import Tensor

from dex_rl.algos.losses import ValueLoss, explained_variance
from dex_rl.algos.ppo.config import CriticConfig
from dex_rl.core.losses import LossRegistry
from dex_rl.core.optimizer_step import optimizer_step
from dex_rl.core.planner import build_planner, extract_planner_metadata
from dex_rl.core.plugin import normalize_block
from dex_rl.core.policy import OBS_NORMALIZER_MODULE
from dex_rl.core.roles import one_block
from dex_rl.core.types import CRITIC_OBS_KEY, VALUE_KEY, TensorSpec, rnn_state_key
from dex_rl.utils.amp import needs_grad_scaler, require_amp_dtype_support, restore_grad_scaler_state
from dex_rl.utils.distributed import DistributedConfig, DistributedContext, unwrap_ddp
from dex_rl.utils.lr_scheduler import (
    AdaptiveLRScheduler,
    build_lr_scheduler,
    reapply_configured_optimizer_lr,
    validate_configured_optimizer_lr,
)
from dex_rl.utils.optim import build_optimizer, current_lr, restore_optimizer_state
from dex_rl.utils.running_norm import RunningNorm
from dex_rl.utils.weight_init import apply_weight_init, validate_weight_init
from neural_blocks import BlockGraph
from neural_blocks.core.block import StatefulBlock

_BUS_OBS_KEY = CRITIC_OBS_KEY
_BUS_H_KEY = rnn_state_key("priv", 0)
_BUS_C_KEY = rnn_state_key("priv", 1)
_BUS_DONES_KEY = "_dones"


class Critic:
    """Asymmetric-AC critic that HAS-A :class:`BlockGraph`.

    API:
        ``estimate(critic_obs, value_normalizer) -> value``
        ``minibatch_plan(view, seq_length, *, metadata)`` /
        ``gather_minibatch(view, rnn_initials, idx)`` / ``advance_obs_stats`` / ``prepare``
        ``critic_context`` (``@optimizer_step("critic", apply_at="critic")``, bound as
        ``critic_opt_step``: the forward and the context the runner sums through the critic's
        ``losses`` registry, the total logged as ``critic_loss``) / ``finish_update``
        ``reset(dones)``
        ``get_hidden_states()`` / ``set_hidden_states(h, c)``

    The trainable graph lives at ``self.net`` (DDP-wrapped on multi-rank;
    unchanged on single-rank). ``self.graph`` is the always-unwrapped
    ``BlockGraph`` for IPC / checkpoint / introspection.
    """

    #: the registry logs the value regression's unweighted scalar under this key; ``critic_loss``
    #: stays the step's total
    VALUE_LOSS_KEY = "privileged_critic_value_loss"

    def __init__(
        self,
        graph: BlockGraph,
        cfg: "CriticConfig | dict",
        *,
        device: str,
        clip_eps: float = 0.2,
        obs_clip: Optional[float] = 5.0,
        num_envs: int = 1,
        dist_ctx=None,
        amp: bool = False,
        amp_dtype: torch.dtype = torch.float16,
        trainable: bool = True,
    ) -> None:
        """Bind the critic graph, its training config and the distributed wrap.

        Requires ``obs_specs`` containing ``critic_obs``; attaches the obs normalizer to
        the graph (so it rides its ``state_dict``) before wrapping it as ``self.net``. A
        trainable critic must declare an ``optimizer`` block (never fabricated);
        ``trainable=False`` builds the rollout/inference wrapper with no optimizer,
        scheduler or AMP.
        """
        raw_cfg = cfg if isinstance(cfg, dict) else {}
        if isinstance(cfg, dict):
            cfg = CriticConfig.from_dict(cfg)   # the dataclass default fills an absent weight_init

        # Parse obs_specs — required so critic knows its input shape and keys.
        if "obs_specs" not in raw_cfg:
            raise ValueError(
                "critic config must include 'obs_specs' declaring the "
                "critic input tensor(s). Example:\n"
                "  obs_specs:\n"
                "    critic_obs: {shape: [100], dtype: float32}"
            )
        self.obs_specs: Dict[str, TensorSpec] = {
            k: TensorSpec(k, tuple(v["shape"]), dtype=v.get("dtype", "float32"))
            for k, v in raw_cfg["obs_specs"].items()
        }
        self.obs_keys = list(self.obs_specs.keys())
        self.additional_obs_keys = [key for key in self.obs_keys if key != _BUS_OBS_KEY]
        if _BUS_OBS_KEY not in self.obs_specs:
            raise ValueError(
                f"critic obs_specs must include {_BUS_OBS_KEY!r}. "
                f"Got keys: {list(self.obs_specs.keys())}"
            )
        critic_obs_shape = tuple(self.obs_specs[_BUS_OBS_KEY].shape)

        self.device        = device
        self.clip_eps      = clip_eps if cfg.clip_eps is None else cfg.clip_eps
        self.dist          = dist_ctx or DistributedContext()

        self.num_epochs      = cfg.num_epochs
        self.minibatch_size       = cfg.minibatch_size
        self.micro_batch_size     = cfg.micro_batch_size
        self.clip_value       = cfg.clip_value
        self.fail_on_nonfinite_grad = cfg.fail_on_nonfinite_grad
        self.normalize_input  = cfg.normalize_input
        self.zero_rnn_on_done = cfg.zero_rnn_on_done
        # The critic contracts on the bus key ``value`` (estimate, critic_context), so exactly one
        # block of its graph must declare it.
        one_block(graph.blocks, VALUE_KEY, owner="privileged_critic")
        # The critic's loss terms are a registry the step sums: the value regression.
        self.losses = LossRegistry()
        self.losses.add(ValueLoss(name=self.VALUE_LOSS_KEY, clip_value=self.clip_value, clip_eps=self.clip_eps,
                                  report_metrics=False, apply_at="critic"))
        self.shuffle_data     = cfg.shuffle_data
        self.num_updates      = cfg.num_updates
        self._update_count    = 0
        self._num_envs        = num_envs
        self.planner = build_planner(cfg.planner, shuffle=self.shuffle_data, block_path="critic.planner")
        planner_cfg = normalize_block(cfg.planner, "critic.planner")
        if planner_cfg is None:
            planner_cfg = {"type": "EpochPermutation"}
        if cfg.amp is not None:
            if not isinstance(cfg.amp, bool):
                raise ValueError("critic.amp must be boolean or null to inherit actor precision")
            amp = cfg.amp

        for m in graph.modules():
            if isinstance(m, torch.nn.Linear) and m.bias is not None:
                torch.nn.init.zeros_(m.bias)
        apply_weight_init(graph, validate_weight_init(cfg.weight_init, where="critic.weight_init"))

        # Normalizer rides in graph.state_dict() (checkpoint + IPC alias).
        # Attached before the DDP wrap; not run as a block (graph iterates
        # self.blocks, not all submodules).
        self.obs_normalizer: Optional[RunningNorm] = None
        if self.normalize_input and critic_obs_shape is not None:
            norm = RunningNorm(critic_obs_shape, clip=obs_clip, initial_count=1.0).to(device)
            graph.add_module(OBS_NORMALIZER_MODULE, norm)
            self.obs_normalizer = norm

        # Train forwards go through self.net(bus) so DDP hooks sync grads;
        # self.graph stays the bare module (state / IPC / checkpoint).
        self.net = self.dist.wrap_for_training(graph, DistributedConfig(), name="priv_critic")

        if trainable:
            # Require an explicit optimizer (matches PPO) — never fabricate one.
            # A silently-fabricated optimizer with a guessed LR can cost days of
            # GPU time before the critic is noticed to be mistrained.
            if not raw_cfg.get("optimizer"):
                raise ValueError(
                    "critic config must declare an 'optimizer' block, "
                    "e.g. {type: torch.optim.Adam, lr: 3.0e-4}")
            opt_cfg = dict(raw_cfg["optimizer"])
            self.optimizer = build_optimizer(self.graph.parameters(), opt_cfg)
            self._configured_optimizer_lr = current_lr(self.optimizer)
            self.lr_scheduler = build_lr_scheduler(
                self.optimizer, raw_cfg.get("lr_scheduler"),
                dist_ctx=self.dist, num_updates=self.num_updates)
            if isinstance(self.lr_scheduler, AdaptiveLRScheduler):
                # its step takes the policy KL, which the critic never has: finish_update
                # would skip it and the declared schedule would silently never run
                raise ValueError(
                    "critic.lr_scheduler: AdaptiveLRScheduler is KL-adaptive and nothing steps it "
                    "for the critic; declare a per-update scheduler (e.g. LinearLRScheduler) or null. "
                    "A launch recipe that declares one (the --task entry point or a --config_path file; "
                    "--resume reads the critic block from the launch recipe, not from the recorded run) "
                    "launches with the override critic.lr_scheduler=null and the critic keeps its "
                    "constant optimizer lr.")
        else:
            # rollout/inference wrap: never stepped, and schedulers may demand training-only config
            self._configured_optimizer_lr = None
            self.optimizer = None
            self.lr_scheduler = None
        self.amp = bool(amp) and trainable and "cuda" in str(device)
        self.resolved_config = replace(cfg, planner=planner_cfg)
        self.amp_dtype = amp_dtype
        # the algorithm checked the hardware for ITS switch; ``critic.amp: true`` autocasts this
        # step with the algorithm's switch off, so the critic asks for its own
        require_amp_dtype_support(self.amp_dtype, enabled=self.amp, where="critic.amp")
        self._scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp and needs_grad_scaler(self.amp_dtype))

        self._seq_length: int = 1
        self._rnn_block: Optional[StatefulBlock] = next(
            (m for m in self.graph.modules() if isinstance(m, StatefulBlock)), None
        )

    # ------------------------------------------------------------------
    # Module access
    # ------------------------------------------------------------------

    def checkpoint_state(self) -> dict[str, Any]:
        """Return critic learner state under the existing ``priv_critic*`` wire keys."""
        state: dict[str, Any] = {
            "priv_critic": self.graph.state_dict(),
            "priv_critic_update_count": self._update_count,
        }
        if self.optimizer is not None:
            state["priv_critic_optimizer"] = self.optimizer.state_dict()
        if self.lr_scheduler is not None:
            state["priv_critic_lr_scheduler"] = self.lr_scheduler.state_dict()
        if self._scaler.is_enabled():
            state["priv_critic_grad_scaler"] = self._scaler.state_dict()
        return state

    def restore_checkpoint(self, state: dict[str, Any]) -> None:
        """Restore learner state, accepting older checkpoints with only critic weights."""
        if "priv_critic" in state:
            self.graph.load_state_dict(state["priv_critic"])
        if "priv_critic_optimizer" in state:
            if self.optimizer is None:
                raise ValueError("Cannot restore optimizer state into an inference-only critic")
            restore_optimizer_state(self.optimizer, state["priv_critic_optimizer"])
        if "priv_critic_update_count" in state:
            self._update_count = int(state["priv_critic_update_count"])
        if "priv_critic_lr_scheduler" in state:
            if self.lr_scheduler is None:
                warnings.warn(
                    "Checkpoint priv_critic_lr_scheduler is not restored because "
                    "critic.lr_scheduler is disabled; retaining the restored optimizer LR",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                self.lr_scheduler.load_state_dict(state["priv_critic_lr_scheduler"])
        if "priv_critic_grad_scaler" in state:
            restore_grad_scaler_state(
                self._scaler, state["priv_critic_grad_scaler"],
                checkpoint_key="priv_critic_grad_scaler",
            )

    def rewrap_distributed(self) -> None:
        """Replace the reducer after membership changes, preserving graph storage."""
        self.net = self.dist.wrap_for_training(self.graph, DistributedConfig(), name="priv_critic")

    @property
    def graph(self) -> BlockGraph:
        """Bare BlockGraph (DDP-unwrapped) for IPC / checkpoint / state ops.
        Never the training forward — that goes through ``self.net``."""
        return unwrap_ddp(self.net)

    @property
    def is_recurrent(self) -> bool:
        """Whether the graph holds a ``StatefulBlock`` (hidden state is stored and restored)."""
        return self._rnn_block is not None

    # Module-like delegators (the wrapper isn't an nn.Module) so the rollout
    # assembly can chain .to().eval().requires_grad_(False). Forward to graph.
    def to(self, *args, **kwargs) -> "Critic":
        """Move the graph and normalizer; returns ``self`` so rollout assembly can chain calls."""
        self.graph.to(*args, **kwargs)
        if self.obs_normalizer is not None:
            self.obs_normalizer.to(*args, **kwargs)
        return self

    def eval(self) -> "Critic":
        """Put the bare graph in eval mode; returns ``self`` for chaining."""
        self.graph.eval()
        return self

    def train(self, mode: bool = True) -> "Critic":
        """Set the bare graph's training mode; returns ``self`` for chaining."""
        self.graph.train(mode)
        return self

    def requires_grad_(self, requires_grad: bool = True) -> "Critic":
        """Toggle gradients on the bare graph's parameters; returns ``self`` for chaining."""
        self.graph.requires_grad_(requires_grad)
        return self

    def resolve_minibatch_size(self, size: int) -> None:
        """Adopt the minibatch size the algorithm resolved for a null ``minibatch_size`` at bind,
        in the live schedule and in :attr:`resolved_config`, so the two never disagree."""
        self.minibatch_size = size
        self.resolved_config = replace(self.resolved_config, minibatch_size=size)

    def validate_configured_optimizer_lr(self) -> float | None:
        """Validate LR reapplication without changing optimizer or scheduler state."""
        if self.optimizer is None or self._configured_optimizer_lr is None:
            return None
        return validate_configured_optimizer_lr(
            self.lr_scheduler, self._configured_optimizer_lr)

    def reapply_configured_optimizer_lr(self) -> float | None:
        """Restore the configured LR after loading a donor optimizer state."""
        if self.optimizer is None or self._configured_optimizer_lr is None:
            return None
        return reapply_configured_optimizer_lr(
            self.optimizer, self.lr_scheduler, self._configured_optimizer_lr)

    def summary(self) -> str:
        """Multi-line architecture summary (graph + normalizer + training cfg)."""
        g = self.graph
        lines = list(g.summary().split("\n")) if hasattr(g, "summary") else [g.__class__.__name__]
        if self.obs_normalizer is not None:
            norm_sum = (self.obs_normalizer.summary()
                        if hasattr(self.obs_normalizer, "summary")
                        else self.obs_normalizer.__class__.__name__)
            lines.append(f"obs_normalizer: {norm_sum}")
        extras = []
        if self.lr_scheduler is not None:
            extras.append(type(self.lr_scheduler).__name__)
        if self.shuffle_data:
            extras.append("shuffle")
        if self.clip_value:
            extras.append("clip_value")
        if extras:
            lines.append(f"training: {', '.join(extras)}  "
                         f"epochs={self.num_epochs}  mb={self.minibatch_size}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def estimate(
        self,
        critic_obs: Tensor,
        value_normalizer: Optional[RunningNorm] = None,
        *,
        inputs: Optional[Dict[str, Tensor]] = None,
    ) -> Tensor:
        """Value estimate for rollout collection (no grad, step mode)."""
        x = critic_obs.float()
        if self.obs_normalizer is not None:
            x = self.obs_normalizer.normalize(x)
        bus = {_BUS_OBS_KEY: x}
        for key in self.additional_obs_keys:
            if inputs is None or key not in inputs:
                raise ValueError(f"Critic requires declared input {key!r}")
            bus[key] = inputs[key]
        with torch.no_grad():
            out = self.graph.predict(bus)
        val = out["value"]
        if value_normalizer is not None:
            val = value_normalizer.denormalize(val.unsqueeze(-1)).squeeze(-1)
        return val

    # ------------------------------------------------------------------
    # Update: the algorithm's schedule (``Algorithm._critic_epochs``) iterates ``minibatch_plan``,
    # gathers each minibatch (``gather_minibatch``), runs ``advance_obs_stats`` on epoch 0, and
    # hands each ``prepare``d minibatch to the bound ``critic_opt_step`` -- eager, compiled or
    # recorded by the algorithm's StepRunner.
    # ------------------------------------------------------------------

    def minibatch_plan(
        self,
        view: Dict[str, Tensor],
        seq_length: int,
        *,
        metadata: dict[str, Tensor] | None = None,
    ) -> Iterator[tuple[int, Tensor]]:
        """The critic's own minibatch schedule over the algorithm's flat or window view, before
        any gather: ``(epoch, idx)`` per minibatch, ``num_epochs`` passes of ``minibatch_size``
        rows (windows when ``seq_length > 1``), shuffled when ``shuffle_data``; ``idx`` is the
        view rows the minibatch holds, which :meth:`gather_minibatch` gathers.

        Every step is a DDP collective, so the ranks must yield the same number of minibatches
        per epoch: the algorithm refuses at bind a group whose ranks hold different row counts
        or declare the critic input on some ranks only, and the schedule here runs the
        planner's stream as is. A view that lacks the critic input or has no rows is a fault,
        not a skip. The value targets are not this schedule's concern: :meth:`prepare` applies
        the value normalizer (or takes the learner's normalized columns) on each minibatch it
        is given."""
        if self.optimizer is None:
            raise RuntimeError(
                "Critic was built with trainable=False "
                "(rollout/inference wrapper) — it has no update"
            )
        self._seq_length = seq_length
        # The bound storage declares the critic input and the row count on every rank alike
        # (the host partitions one batch over equal shards and binds one config), so a view
        # without them is a fault, not a skip: a rank returning early would leave its peers
        # blocked in the critic step's collectives.
        rows_here = next(iter(view.values())).shape[0]
        if _BUS_OBS_KEY not in view or rows_here == 0:
            raise RuntimeError(
                f"critic: the view lacks {_BUS_OBS_KEY!r} or has no rows although the bound "
                "storage declares it on every rank")
        rows = next(iter(view.values()))
        total = rows.shape[0]
        chunk = max(self.minibatch_size // seq_length, 1) if seq_length > 1 else self.minibatch_size
        if metadata is None:
            metadata = extract_planner_metadata(view, total)
        yield from self.planner.plan(
            total, chunk, self.num_epochs, device=rows.device, can_slice=False, meta=metadata
        )

    def gather_minibatch(
        self, view: Dict[str, Tensor], rnn_initials: Optional[Dict[str, Tensor]], idx: Tensor
    ) -> Dict[str, Tensor]:
        """The view rows ``idx`` as a minibatch: every column, the per-window recurrent initials
        in cuDNN's ``(layers, B, U)`` layout, and the rows themselves as ``_batch_idx``."""
        batch = {name: tensor[idx] for name, tensor in view.items()}
        for key, initials in (rnn_initials or {}).items():
            batch[key] = initials[idx].transpose(0, 1).contiguous()
        batch["_batch_idx"] = idx
        return batch

    def finish_update(self) -> None:
        """End of the critic's epochs: the update count and the per-update LR schedule."""
        self._update_count += 1
        if self.lr_scheduler is not None and not isinstance(self.lr_scheduler, AdaptiveLRScheduler):
            self.lr_scheduler.step()

    def advance_obs_stats(self, batch: Dict[str, Tensor], fresh: Optional[Tensor]) -> None:
        """Advance the critic-obs statistics from the minibatch's fresh rows (every row when
        ``fresh`` is ``None``); pure device work."""
        rows = batch[_BUS_OBS_KEY].float()
        self.obs_normalizer.update(rows if fresh is None else rows[fresh])

    def prepare(
        self, batch: Dict[str, Tensor], value_normalizer: Optional[RunningNorm]
    ) -> Dict[str, Tensor]:
        """A copy of the minibatch with the critic obs and the value targets normalized: the
        learner's pre-normalized ``_norm_return`` / ``_norm_value`` columns when it supplies
        them, else ``value_normalizer``, else the raw ``value`` as ``old_value``. Statistics
        never move here (:meth:`advance_obs_stats`).
        """
        out = dict(batch)
        if self.obs_normalizer is not None:
            out[_BUS_OBS_KEY] = self.obs_normalizer.normalize(batch[_BUS_OBS_KEY].float())
        if "_norm_return" in batch and "_norm_value" in batch:
            out["return"] = batch["_norm_return"]
            out["old_value"] = batch["_norm_value"]
        elif value_normalizer is not None:
            out["return"]    = value_normalizer.normalize(
                batch["return"].unsqueeze(-1)
            ).squeeze(-1)
            out["old_value"] = value_normalizer.normalize(
                batch["value"].unsqueeze(-1)
            ).squeeze(-1)
        else:
            out["old_value"] = batch["value"]
        return out

    @optimizer_step("critic", optimizer="optimizer", scaler="_scaler", amp="amp", apply_at="critic",
                    diagnostics=("value_new", "returns"), total_metric="critic_loss",
                    fail_on_nonfinite="fail_on_nonfinite_grad")
    def critic_context(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """The critic's optimizer step on a prepared minibatch: the forward through ``self.net(bus)``
        (DDP hooks fire on backward; the runner opens the autocast the critic's ``amp`` decides)
        and the context the step hands the ``losses`` registry (the value regression). The
        registry's logs ride in the step's metrics as 0-dim device tensors under the terms' names
        and the weighted total under ``critic_loss`` (the accumulator averages them over the
        update's minibatches; one batched host read). A recurrent critic is seeded from the
        window's stored initials and its rollout state put back after. The step hands back the
        minibatch's ``value_new`` / ``returns`` detached, for the once-per-update explained
        variance."""
        return self._loss_context(self._forward(batch), batch)

    def _forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """The graph's bus outputs on a prepared minibatch through ``self.net`` (DDP's hooks fire
        on backward). The bus carries every declared critic input; a recurrent critic is seeded
        from the window's stored initials and its rollout state put back after."""
        bus: Dict[str, Tensor] = {key: batch[key] for key in self.additional_obs_keys}
        bus[_BUS_OBS_KEY] = batch[_BUS_OBS_KEY].float()
        saved_state = None
        if self.is_recurrent and _BUS_H_KEY in batch:
            saved_state = self.graph.get_state()
            self._rnn_block.set_state((batch[_BUS_H_KEY], batch[_BUS_C_KEY]))
            if self.zero_rnn_on_done and "done" in batch:
                bus[_BUS_DONES_KEY] = batch["done"]
        try:
            return self.net(bus)
        finally:
            if saved_state is not None:
                self.graph.set_state(saved_state)

    def _loss_context(self, out: Dict[str, Tensor], batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """The value regression's context for one minibatch: one prediction per sample
        ((B, 1), (B,) or (B, T, 1) -> (B*T,), so a one-row minibatch stays one row instead of a
        scalar; the targets flatten in lockstep)."""
        val = out["value"].reshape(-1)
        S = self._seq_length
        returns = batch["return"].reshape(-1) if S > 1 else batch["return"]
        old_value = batch["old_value"].reshape(-1) if S > 1 else batch["old_value"]
        return {"value_new": val, "returns": returns, "old_value": old_value}

    @staticmethod
    def update_diagnostics(ctx: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Once-per-update diagnostics from the LAST minibatch's step context: the explained
        variance of the value. Computed by the caller after the epochs, outside the recorded
        step, so it costs one minibatch's worth per update instead of one per minibatch."""
        if not ctx:
            return {}
        return {"privileged_critic_explained_variance": explained_variance(ctx["value_new"].float(), ctx["returns"].float())}

    # ------------------------------------------------------------------
    # Recurrent state management
    # ------------------------------------------------------------------

    def reset(self, dones: Tensor) -> None:
        """Zero hidden states for finished envs (across every StatefulBlock)."""
        if self.zero_rnn_on_done:
            self.graph.reset_state(dones)

    def get_hidden_states(self) -> Optional[Tuple[Tensor, Tensor]]:
        """Return ``(h, c)`` for the critic's recurrent block.

        Lazy-allocates zeros on the first call so PPO's
        ``_declare_buffer_tensors`` can read the shape before any forward.
        """
        if self._rnn_block is None:
            return None
        if self._rnn_block.get_state() is None:
            ref = next(self.graph.parameters(), None)
            device = ref.device if ref is not None else "cpu"
            dtype = ref.dtype if ref is not None else None
            self.graph.init_state(self._num_envs, device, dtype)
        return self._rnn_block.get_state()

    def set_hidden_states(self, h: Tensor, c: Tensor) -> None:
        """Restore ``(h, c)`` on the recurrent block; no-op for a feed-forward critic."""
        if self._rnn_block is not None:
            self._rnn_block.set_state((h, c))

    # ------------------------------------------------------------------
    # Normalizer attachment
    # ------------------------------------------------------------------

    def set_obs_normalizer(self, normalizer: RunningNorm) -> None:
        """Attach/replace the critic-obs normalizer (rollout IPC-placeholder
        path). Stored on the graph under the shared obs-normalizer slot;
        alias on self."""
        self.graph.add_module(OBS_NORMALIZER_MODULE, normalizer)
        self.obs_normalizer = normalizer
