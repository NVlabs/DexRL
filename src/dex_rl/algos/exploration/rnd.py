"""Random Network Distillation (Burda et al., arXiv 1810.12894).

Intrinsic reward = per-sample mean squared error between a frozen,
randomly-initialized target embedding and a trained predictor embedding of the
*next* observation. The error decays as the predictor learns, so novel states
pay and familiar ones stop paying — the predictor's learning speed IS the
novelty decay rate, which is what ``update_proportion`` throttles.

Faithful to the official OpenAI implementation, with deviations documented in
docs/design_record.md: the bonus and the predictor loss share one reduction (mean over the
embedding dim), obs whitening (clip ``±obs_clip``) applies to both nets and
never to the policy path, the optional reward normalization divides by the
running std of a never-reset discounted intrinsic-return accumulator
(``return_std``) or of the raw prediction error itself (``reward_std``), and
the predictor trains on the exact whitened stream the bonus was computed on
with a Bernoulli keep-mask (``sum(mask·loss)/max(sum(mask),1)``) redrawn per
minibatch. On-policy, PPO gathers each minibatch's rows with
:meth:`RND.train_rows` and steps the predictor with :meth:`RND.train_step`
from its own minibatch loop (rsl_rl's arrangement) with each minibatch's flat
row indices, on the first epoch only or on every epoch per
``predictor_update``; off-policy, :meth:`RND.score_batch` steps the predictor
on every sampled batch and scores it under the stepped predictor. Either way
the predictor keeps its own optimizer, because dex-rl policy LRs ride
schedules the predictor must not follow.

Target and predictor are :class:`~neural_blocks.BlockGraph`\\ s built from
``target_graph`` / ``predictor_graph`` config sections — any obs-to-embedding
wiring works (multi-key curiosity states concat via ``ConcatBlock``); the
references make the predictor deeper than the target for more consistent
reward curves. Both graphs must write the same single output bus key with the
same shape, checked by a dummy forward at construction, along with a
distinctness probe: an RND whose target equals its predictor scores an
identically-zero bonus and silently explores nothing.
"""
from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.algos.exploration.base import IntrinsicRewardModule
from dex_rl.core.optimizer_step import OptimizerStep, optimizer_step
from dex_rl.core.types import TensorSpec
from dex_rl.utils.distributed import DistributedConfig, DistributedContext, unwrap_ddp
from dex_rl.utils.lr_scheduler import (
    reapply_configured_optimizer_lr,
    validate_configured_optimizer_lr,
)
from dex_rl.utils.optim import build_optimizer, current_lr
from dex_rl.utils.reward_norm import RewardNormalizer
from dex_rl.utils.running_norm import RunningNormDict
from dex_rl.utils.weight_init import apply_weight_init, validate_weight_init

if TYPE_CHECKING:
    from neural_blocks import BlockGraph


# Count shared update boundaries, never rank-local fresh batches.
_CONSTANT_OBS_STARTUP_MERGES = 10


def _optional_predictor_update(cfg: dict) -> str | None:
    """``predictor_update`` when the block carries it, ``None`` when absent. A present-but-null
    key is refused: it is neither the on-policy setting PPO reads nor the absence the off-policy
    path requires, and a run config recording ``null`` would state a value no run honours."""
    if "predictor_update" in cfg and cfg["predictor_update"] is None:
        raise ValueError(
            "exploration.predictor_update: null is not a setting -- set first_epoch | every_epoch "
            "on the on-policy path, or omit the key on the off-policy one "
            "(IntrinsicRewardModule.predictor_update).")
    return cfg.get("predictor_update")


def _require(cfg: dict, key: str) -> Any:
    """Return ``cfg[key]`` (value may be ``None``); raise if the key is absent."""
    if key not in cfg:
        raise ValueError(
            f"algo_cfg.exploration (RND) requires an explicit {key!r}; no default "
            f"is substituted.")
    return cfg[key]


def _build_graph(graph_cfg: dict, device: str, weight_init: str) -> "BlockGraph":
    """Build the target or the predictor; ``weight_init`` (``exploration.weight_init``)
    is applied to each independently, before the target is frozen and broadcast."""
    from dex_rl.nn import blocks  # noqa: F401 — trigger block registration
    from neural_blocks import BlockGraph, BlockGraphConfig
    graph = BlockGraph.from_config(
        BlockGraphConfig.from_dict(graph_cfg, verbose=False)).to(device)
    apply_weight_init(graph, weight_init)
    return graph


class RND(IntrinsicRewardModule):
    """Random Network Distillation intrinsic-reward module."""

    #: RND always trains a predictor, so its optimizer is never ``None`` (narrows the
    #: contract's ``Optimizer | None``).
    optimizer: torch.optim.Optimizer
    VALID_KEY = "_rnd_valid"
    #: A micro-batch's per-row loss weights among its step inputs (:meth:`whole_minibatch`).
    LOSS_WEIGHT_KEY = "_rnd_loss_weight"

    def __init__(
        self,
        target: "BlockGraph",
        predictor: "BlockGraph",
        obs_specs: dict[str, TensorSpec],
        *,
        weight: float,
        obs_clip: float | None,
        update_proportion: float,
        predictor_update: str | None,
        optimizer_cfg: dict,
        reward_normalizer: RewardNormalizer,
        num_envs: int,
        device: str,
        output_key: str | None = None,
        dist_ctx: DistributedContext | None = None,
    ) -> None:
        """Bind the two graphs, the predictor optimizer and both normalizers, then validate.

        The target is frozen and broadcast from rank 0; the predictor is DDP-wrapped as
        ``self.net`` with its own optimizer; the curiosity obs get a data-only
        ``RunningNormDict``. Rejects ``update_proportion`` outside (0, 1] and an unknown
        ``predictor_update``; :meth:`_validate_graphs` then resolves the embedding key and
        refuses identical embeddings. ``rnd_opt_step`` (the off-policy predictor step as an
        :class:`~dex_rl.core.optimizer_step.OptimizerStep`, declared on :meth:`predictor_loss`)
        is bound by the owning algorithm's ``_bind_optimizer_steps``.
        """
        super().__init__(obs_specs, weight)
        if self.VALID_KEY in obs_specs:
            raise ValueError(f"RND observation key {self.VALID_KEY!r} is reserved for row validity")
        if self.LOSS_WEIGHT_KEY in obs_specs:
            raise ValueError(
                f"RND observation key {self.LOSS_WEIGHT_KEY!r} is reserved for a micro-batch's "
                f"loss weights"
            )
        self._num_envs = int(num_envs)
        if not 0.0 < update_proportion <= 1.0:
            raise ValueError(
                f"exploration.update_proportion must be in (0, 1], got "
                f"{update_proportion} (the Bernoulli keep-probability of predictor "
                f"loss samples; the paper scales it ~32/num_envs).")
        # Ownership: see ``IntrinsicRewardModule.predictor_update``. ``None`` means the key
        # was absent (``from_config`` refuses a present-but-null one), and the contract's
        # class default stands.
        if predictor_update is not None and predictor_update not in ("first_epoch", "every_epoch"):
            raise ValueError(
                f"exploration.predictor_update must be 'first_epoch' or "
                f"'every_epoch', got {predictor_update!r} (which of the "
                f"algorithm's minibatch epochs step the predictor).")
        self.update_proportion = float(update_proportion)
        if predictor_update is not None:
            self.predictor_update = predictor_update
        self.device = device
        self.dist = dist_ctx or DistributedContext()

        # The target defines the bonus; it is frozen by construction — config
        # cannot express an unfrozen one — and broadcast from rank 0 so every
        # rank scores against the same random function.
        self.target = target
        self.target.eval()
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.dist.broadcast_weights(self.target)

        # Training forwards go through self.net(bus) so DDP grad hooks fire;
        # self.predictor is the bare graph (scoring / checkpoint / optimizer).
        self.net = self.dist.wrap_for_training(
            predictor, DistributedConfig(), name="rnd_predictor")
        self.optimizer = build_optimizer(self.predictor.parameters(), optimizer_cfg)
        self._configured_optimizer_lr = current_lr(self.optimizer)
        # The module runs fp32 regardless of algo amp — the bonus is a variance-scale quantity
        # and the nets are small: its step declares no autocast and its scaler is constructed
        # disabled.
        self.amp = False
        self._scaler = torch.amp.GradScaler("cuda", enabled=False)

        # Whitening of the curiosity obs, applied to BOTH nets and never to
        # the policy path. initial_count=0 keeps the statistics pure data —
        # score_rollout advances them from the first rollout before the first
        # bonus, which replaces the paper's random-agent warmup phase.
        self.obs_normalizer = RunningNormDict(
            {k: spec.shape for k, spec in obs_specs.items()},
            clip=None if obs_clip is None else float(obs_clip),
            initial_count=0.0,
        ).to(device)
        # No .eval() here: unlike the policy path, RND drives the normalizer
        # through explicit update()/normalize() calls, which never consult
        # the train/eval flag — the explicit-call discipline is the guard.

        self.reward_normalizer = reward_normalizer

        self._out_key = self._validate_graphs(output_key)
        self._train_inputs: dict[str, Tensor] | None = None
        # The keep-mask draws from a module-owned generator: on the global RNG
        # its draws would interleave with the algorithm's minibatch shuffling,
        # so merely enabling exploration would reorder the policy's batches
        # and break paired-seed comparisons even at weight 0.
        self._mask_rng = torch.Generator(device=device)
        # Host-side record that the obs statistics hold a counted batch (set by _attest_stats
        # after an update, a merge or a restore): score() decides its guard on it instead of
        # reading a device count per call.
        self._stats_advanced = False
        self._constant_obs_key: str | None = None
        self._constant_obs_checks_remaining = _CONSTANT_OBS_STARTUP_MERGES
        self._mask_rng.manual_seed(int(torch.initial_seed()) % (2**63 - 1))
        #: The off-policy predictor step (see :meth:`predictor_loss`); bound by the owning
        #: algorithm's ``_bind_optimizer_steps`` under its runner -- eager, compiled or recorded
        #: with the algorithm's own gradient step. ``None`` on the on-policy path, which steps
        #: the predictor through :meth:`train_step`. (``predictor_update`` is that path's
        #: epoch gate, see the base contract.)
        self.rnd_opt_step: OptimizerStep | None = None

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: dict, *, num_envs: int, gamma: float, device: str,
                    dist_ctx: DistributedContext | None = None) -> "RND":
        """Build from the resolved ``algo_cfg.exploration`` block; every knob is required
        except ``predictor_update`` (ownership: ``IntrinsicRewardModule.predictor_update``).

        ``reward_normalization`` reuses the ``normalization.reward`` schema and admits either
        running-std mode; a scalar mode or ``scale`` is refused, since this stream's one
        scalar is ``weight``. ``gamma`` is the algo discount for the ``return_std``
        accumulator.
        """
        obs_specs = {
            k: TensorSpec(k, tuple(v["shape"]), dtype=v.get("dtype", "float32"))
            for k, v in _require(cfg, "obs_specs").items()
        }

        # Reward normalization reuses the normalization.reward schema and
        # builder verbatim; omitted block ⇒ identity (raw error, Schwarke
        # et al.). ``mode: scalar`` is rejected because this stream's scalar
        # lives in exactly one place — ``weight`` (the running-std modes drop
        # ``scale``, so a scalar here could only ever be a second constant
        # multiplying into the same number).
        rn_cfg = dict(cfg.get("reward_normalization") or {})
        if "scale" in rn_cfg or (rn_cfg.get("enabled", False)
                                 and rn_cfg.get("mode") == "scalar"):
            raise ValueError(
                "exploration.reward_normalization does not take a scalar/scale — "
                "the stream's scaling is exploration.weight (single source). Use "
                "{enabled: false} plus weight for pure scaling, "
                "{mode: return_std, g_max: .inf} for the paper's normalization, or "
                "{mode: reward_std} for the std of the errors themselves.")
        # RewardNormalizer.from_config takes no allowed-key set, so a dropped block would
        # build the pooled statistic without notice.
        if "per_task" in rn_cfg:
            raise ValueError(
                "exploration.reward_normalization.per_task: per-task reward normalization is "
                "not in this release; omit the key for the pooled statistic")
        reward_normalizer = RewardNormalizer.from_config(
            rn_cfg, num_envs=num_envs, gamma=gamma, device=device,
            where="algo_cfg.exploration.reward_normalization")
        # Filled by _resolve_exploration_cfg when omitted; see dex_rl.utils.weight_init.
        weight_init = validate_weight_init(_require(cfg, "weight_init"),
                                           where="algo_cfg.exploration.weight_init")

        return cls(
            _build_graph(_require(cfg, "target_graph"), device, weight_init),
            _build_graph(_require(cfg, "predictor_graph"), device, weight_init),
            obs_specs,
            weight=float(_require(cfg, "weight")),
            obs_clip=_require(cfg, "obs_clip"),
            update_proportion=float(_require(cfg, "update_proportion")),
            predictor_update=_optional_predictor_update(cfg),
            optimizer_cfg=dict(_require(cfg, "optimizer")),
            reward_normalizer=reward_normalizer,
            num_envs=num_envs,
            device=device,
            # Optional: only needed when the graphs have intermediate bus keys
            # (multi-key concat) so the embedding cannot be inferred.
            output_key=cfg.get("output_key"),
            dist_ctx=dist_ctx,
        )

    def validate_membership_change(self) -> None:
        """Stream-local return accumulators need separate migration."""
        if self.reward_normalizer.mode == "return_std":
            raise ValueError("Elastic RND return_std needs per-stream accumulator migration")

    def rewrap_distributed(self) -> None:
        """Rebuild the predictor's reducer, preserving its Parameters and optimizer."""
        self.validate_membership_change()
        self.net = self.dist.wrap_for_training(self.predictor, DistributedConfig(), name="rnd_predictor")
        self.dist.broadcast_weights(self.target)

    @property
    def predictor(self) -> BlockGraph:
        """Bare predictor graph (DDP-unwrapped) — scoring / checkpoint /
        optimizer params. Training forwards go through ``self.net``."""
        return unwrap_ddp(self.net)

    def _validate_graphs(self, output_key: str | None) -> str:
        """Dummy-forward both graphs: resolve the embedding key (inferred when
        the graphs write exactly one shared new key, explicit ``output_key``
        otherwise), check matching shapes, and require a non-zero error on
        random inputs (distinctness)."""
        probe = {k: torch.randn((4, *spec.shape), device=self.device)
                 for k, spec in self.obs_specs.items()}
        with torch.no_grad():
            t_out = self.target(dict(probe))
            p_out = self.predictor(dict(probe))
        t_new = {k for k in t_out if k not in probe}
        p_new = {k for k in p_out if k not in probe}
        if output_key is not None:
            if output_key not in t_new or output_key not in p_new:
                raise ValueError(
                    f"exploration.output_key {output_key!r} is not written by "
                    f"both graphs; target wrote {sorted(t_new)}, predictor "
                    f"{sorted(p_new)}.")
            out_key = output_key
        elif len(t_new) == 1 and t_new == p_new:
            out_key = next(iter(t_new))
        else:
            raise ValueError(
                f"RND cannot infer the embedding key: target wrote "
                f"{sorted(t_new)}, predictor {sorted(p_new)}. Graphs with "
                f"intermediate bus keys (e.g. a concat) must name the embedding "
                f"via exploration.output_key.")
        if t_out[out_key].shape != p_out[out_key].shape:
            raise ValueError(
                f"RND target/predictor embedding shapes differ for {out_key!r}: "
                f"{tuple(t_out[out_key].shape)} vs {tuple(p_out[out_key].shape)}.")
        if not bool((t_out[out_key] - p_out[out_key]).pow(2).mean() > 0.0):
            raise ValueError(
                "RND target and predictor produce identical embeddings at "
                "construction — the bonus would be identically zero and the module "
                "silently inert. The two graphs must be independently initialized.")
        return out_key

    # ------------------------------------------------------------------
    # Bonus computation
    # ------------------------------------------------------------------

    def _flatten(self, obs: dict[str, Tensor]) -> tuple[dict[str, Tensor], tuple]:
        """Fold leading dims to one batch dim per key; return the lead shape."""
        lead: tuple | None = None
        flat: dict[str, Tensor] = {}
        for k in self.obs_keys:
            feature = self.obs_specs[k].shape
            v = obs[k].float()
            v_lead = tuple(v.shape[: v.dim() - len(feature)])
            if lead is None:
                lead = v_lead
            elif v_lead != lead:
                raise ValueError(
                    f"exploration obs leading shapes disagree: {k!r} has {v_lead}, "
                    f"expected {lead}.")
            flat[k] = v.reshape(-1, *feature)
        assert lead is not None
        return flat, lead

    def _error(self, normed_flat: dict[str, Tensor],
               target_emb: Tensor | None = None) -> Tensor:
        """Per-sample mean-squared embedding error, ``(B,)`` — the same
        reduction the predictor loss uses (the official code's choice; a sum
        only rescales what the normalization absorbs). ``target_emb``: the frozen
        target's embedding of these rows when the caller already has it (the
        predictor step does)."""
        with torch.no_grad():
            if target_emb is None:
                target_emb = self.target(dict(normed_flat))[self._out_key]
            p_emb = self.predictor(dict(normed_flat))[self._out_key]
            return (target_emb - p_emb).pow(2).mean(dim=-1)

    def _masked_inputs(self, flat: dict[str, Tensor], valid: Tensor | None) -> dict[str, Tensor]:
        """Sanitize absent observations before networks see them."""
        if valid is None:
            return flat
        safe = {}
        for key, value in flat.items():
            replacement = torch.zeros_like(value)
            mask = valid.reshape(-1, *([1] * (value.ndim - 1)))
            safe[key] = torch.where(mask, value, replacement)
        return safe

    def _advance(self, next_obs: dict[str, Tensor], *, reward_stats: bool = True,
                 valid: Tensor | None = None) -> None:
        """Advance the obs statistics — and, when ``reward_stats``, the reward
        statistics — from fresh ordered rows. The return filter is the discounted return
        of the fresh error stream and only exists here; the statistic of scored batches
        (``reward_std``) advances in :meth:`score_batch`, so the off-policy path passes
        ``reward_stats`` only for the return filter. This method only advances local
        statistics and issues no collective; callers merge once per batch / update on
        every rank, so the collective count never depends on a rank's fresh/replayed mix."""
        flat, lead = self._flatten(next_obs)
        flat_valid = None if valid is None else valid.reshape(-1)
        flat = self._masked_inputs(flat, flat_valid)
        # Statistics only advance from time-ordered per-env rows: a flat batch
        # would broadcast each row's error into EVERY env's return accumulator
        # (G is per-env), silently corrupting the normalizer. Checked before
        # any stat moves so a bad call leaves no partial update. score() is the
        # stat-free entry for sampled/flat data.
        ordered = (len(lead) == 2 and lead[1] == self._num_envs) or (
            len(lead) == 1 and self._num_envs == 1)
        if not ordered:
            raise ValueError(
                f"advance_stats expects time-ordered rows shaped "
                f"(T, {self._num_envs}, *feature) (or (T, *feature) for a single "
                f"env); got leading shape {lead}. Use score() for flat batches.")
        # Catch an unfilled slot while the data plane starts up. This diagnostic
        # has a bounded host/device sync cost; it is not ongoing data validation.
        if self._constant_obs_checks_remaining:
            for k, v in flat.items():
                # A single-env, single-step fresh window needs a second row
                # before being constant has any diagnostic meaning.
                if flat_valid is None:
                    constant = v.shape[0] > 1 and bool((v == v.reshape(-1)[0]).all())
                else:
                    mask = flat_valid.reshape(-1, *([1] * (v.ndim - 1)))
                    lower = torch.where(mask, v, float("inf")).amin()
                    upper = torch.where(mask, v, -float("inf")).amax()
                    constant = bool((flat_valid.sum() > 1) & (lower == upper))
                if constant:
                    self._constant_obs_key = k
                    if not self.dist.is_distributed:
                        self._check_constant_observations()
                    # Fresh rounds differ across ranks; defer the collective
                    # until every rank reaches the common merge boundary.
                    return
        self.obs_normalizer.update(flat, valid=flat_valid)
        self._attest_stats()
        if not (reward_stats and self.reward_normalizer.has_running_stats):
            # Nothing consumes the error here (the statistic of scored batches advances,
            # and merges, per gradient step inside ``score_batch``); the once-per-update
            # merge still runs on every rank, carrying a zero delta.
            return
        err = self._error(self.obs_normalizer.normalize(flat)).reshape(lead)
        rows = err if err.dim() == 2 else err.unsqueeze(-1)
        vrows = None if valid is None else valid.reshape(rows.shape)
        if self.reward_normalizer.scored_batch_statistic:
            # Order-free: one Welford update over the T·N fresh rows equals T per-row
            # updates and costs one host-side call instead of T.
            self.reward_normalizer.update_stats(rows, torch.zeros_like(rows), valid=vrows)
        else:
            # The return filter's per-env accumulator G is a discounted sum in step order,
            # so its rows advance one step at a time. It sees zero dones: the paper's
            # forward filter is never reset at episode ends (non-episodic novelty).
            no_dones = torch.zeros_like(rows[0])
            for t in range(rows.shape[0]):
                self.reward_normalizer.update_stats(
                    rows[t], no_dones,
                    valid=None if vrows is None else vrows[t],
                    advance_invalid=valid is not None)

    def _attest_stats(self) -> None:
        """Host record that the obs statistics hold a counted batch -- the guard ``score()``
        reads. Derived from the count (one device read) only while False, so it costs nothing
        after the first counted batch, and it follows the statistics rather than the call: a
        first fresh batch that ``RunningNorm.update`` skipped as non-finite leaves it False, a
        merge that brings a peer's counted rows to a rank whose own batch was all replayed
        sets it (``_stats_recorded``'s shape on the reward side)."""
        if not self._stats_advanced:
            self._stats_advanced = bool(
                float(next(iter(self.obs_normalizer.norms.values())).count) > 0.0)

    def _check_constant_observations(self) -> None:
        """Report a local wiring fault on every rank before statistics are merged."""
        if not self.dist.any_bool(self._constant_obs_key is not None):
            return
        gathered = self.dist.gather_object(self._constant_obs_key, dst=0)
        if self.dist.is_rank0:
            assert gathered is not None
            offenders = ", ".join(
                f"rank {rank}: {key!r}"
                for rank, key in enumerate(gathered)
                if key is not None
            )
        else:
            offenders = None
        offenders = self.dist.broadcast_object(offenders, src=0)
        raise ValueError(
            "exploration obs contains a key that is constant across all "
            "fresh rows — the collector/data plane is not filling it "
            f"({offenders})."
        )

    def _merge_across_ranks(self, *, startup_check: bool = True) -> None:
        """The batch's one cross-rank merge: unconditional, so a rank whose batch
        held no fresh round still joins the collectives (with a zero delta) -- and
        learns from it that statistics exist (``_attest_stats``)."""
        if startup_check and self._constant_obs_checks_remaining:
            self._check_constant_observations()
            self._constant_obs_checks_remaining -= 1
        self.obs_normalizer.merge_across_ranks(self.dist)
        self._attest_stats()
        if self.reward_normalizer.has_running_stats:
            # Both running-std modes advanced per fresh row locally; a
            # return_std-only merge left reward_std's divisor per-rank.
            self.reward_normalizer.merge_across_ranks(self.dist)

    def advance_stats(self, next_obs: dict[str, Tensor]) -> None:
        """Advance the obs statistics -- and, under ``return_std``, the bonus-reward
        statistics -- from fresh, time-ordered rows, locally (see :meth:`_advance`);
        :meth:`merge_across_ranks` folds them across ranks once per update on every rank.
        No collective runs here: on the shared host this call happens only on the ranks
        whose shard published rows. The return filter is a property of the fresh error
        stream and only exists here; ``reward_std`` is defined on the batches actually
        scored and advances in :meth:`score_batch`.
        """
        self._advance(next_obs, reward_stats=self.reward_normalizer.return_filter)
        self._attest_stats()

    def merge_across_ranks(self, *, startup_check: bool = True) -> None:
        """The off-policy update's one cross-rank merge of the obs and reward statistics
        (:meth:`_merge_across_ranks`, the same merge :meth:`score_rollout` issues per batch):
        unconditional on every rank, so a shard that published nothing this update joins the
        collectives with a zero delta instead of leaving its peers waiting in them.
        Membership-only merges pass ``startup_check=False`` on every rank because
        they have no new observations to validate."""
        self._merge_across_ranks(startup_check=startup_check)

    def score(self, obs: dict[str, Tensor]) -> Tensor:
        """Bonus of ``obs`` under the current statistics and predictor without advancing
        either; any leading shape. Raises until a counted batch has advanced the obs
        statistics (``_stats_advanced``), since whitening by an empty normalizer means nothing.
        """
        if not self._stats_advanced:
            raise RuntimeError(
                "RND.score() called before any statistics were recorded — run "
                "advance_stats() / score_rollout() on fresh rows first.")
        flat, lead = self._flatten(obs)
        normed = self.obs_normalizer.normalize(flat)
        err = self._error(normed).reshape(lead)
        return self.reward_normalizer.normalize(err)

    def _rounds(self, lead: tuple) -> int:
        """Rounds in a ``(T, k*num_envs, *feature)`` batch; rows without a slot
        axis are one single-env round (``_advance`` checks the env count)."""
        if len(lead) == 1:
            return 1
        if len(lead) != 2 or lead[1] % self._num_envs:
            raise ValueError(
                f"score_rollout expects whole rounds of {self._num_envs} envs, shaped "
                f"(T, k*{self._num_envs}, *feature); got leading shape {lead}.")
        return lead[1] // self._num_envs

    @staticmethod
    def _round_is_fresh(mask: Tensor | None, r: int) -> bool:
        """Whether round ``r`` advances statistics: ``None`` or an all-true mask does, an
        all-false one does not, and a partially fresh round is refused because rounds are
        acquired and counted whole.
        """
        if mask is None or bool(mask.all()):
            return True
        if bool(mask.any()):
            raise ValueError(
                f"round {r} of the batch is partially fresh; rounds are acquired and "
                f"counted whole, so statistics advance per round or not at all.")
        return False

    def score_rollout(self, data: dict[str, Tensor],
                      fresh: Tensor | None = None, *,
                      valid: Tensor | None = None) -> tuple[Tensor, dict[str, float]]:
        """On-policy entry: advance statistics per fresh round, score the batch, cache the stream.

        Rounds (``num_envs``-wide column blocks) are fresh or replayed whole; fresh ones advance the
        statistics locally in claim order and one cross-rank merge follows on every rank, so the
        collective count never depends on the mix. The raw next-obs stream is cached env-major for
        :meth:`train_rows` (the predictor step whitens its rows again with the same statistics).
        Returns the bonus over the batch's leading dims and the ``rnd_*`` diagnostics.
        """
        next_obs = self._assemble_next_obs(data)
        flat, lead = self._flatten(next_obs)
        if valid is not None and (valid.dtype != torch.bool or valid.shape != lead):
            raise ValueError("RND validity must be bool and match the decision-row shape")
        flat = self._masked_inputs(flat, valid)
        rounds = self._rounds(lead)
        # Rounds are the unit of acquisition and of ``_times_trained``, so each
        # ``num_envs``-wide block is fresh or replayed whole. Every fresh round
        # advances the statistics locally in claim order, as one update per round
        # would have; freshness is checked for all rounds before any statistic
        # moves. Which rounds are fresh is rank-local (each rank reads its own
        # shard), so the cross-rank merge runs once, after the loop, on every
        # rank: the collective count never depends on the mix.
        if len(lead) == 1:
            blocks = [slice(None)]
            advance = [self._round_is_fresh(fresh, 0)]
        else:
            n = self._num_envs
            blocks = [slice(r * n, (r + 1) * n) for r in range(rounds)]
            advance = [self._round_is_fresh(None if fresh is None else fresh[:, cols], r)
                       for r, cols in enumerate(blocks)]
        for cols, is_fresh in zip(blocks, advance):
            if is_fresh:
                round_valid = valid
                if valid is not None and valid.ndim > 1:
                    round_valid = valid[:, cols]
                self._advance({k: v[:, cols] if v.dim() > 1 else v for k, v in next_obs.items()},
                              valid=round_valid)
        self._merge_across_ranks()
        normed = self.obs_normalizer.normalize(flat)
        err = self._error(normed).reshape(lead)
        if valid is not None:
            err = torch.where(valid, err, 0.0)
        # An initial entirely absent stream has no divisor yet. It must neither invent
        # statistics nor make an all-zero novelty batch fail the normalizer's guard.
        empty_start = valid is not None and not self._stats_advanced and not bool(valid.any())
        bonus = torch.zeros_like(err) if empty_start else self.reward_normalizer.normalize(err)
        if valid is not None:
            bonus = torch.where(valid, bonus, 0.0)
        # The predictor trains on the exact stream the bonus used (the official
        # implementation's pairing; CleanRL's one-step offset is deliberately not
        # copied): the raw rows, whitened again inside the predictor step with the
        # same statistics (they move only in _advance, above). Cached env-major (env
        # outer, time inner) because that is how the algorithm's flat and seq training
        # views are laid out — train_rows receives their row indices, and the t-major
        # fold _flatten produced would silently train on permuted rows.
        if valid is not None:
            flat[self.VALID_KEY] = valid.reshape(-1)
        if err.dim() == 2:
            t_len, n_envs = err.shape
            self._train_inputs = {
                k: v.reshape(t_len, n_envs, *v.shape[1:]).transpose(0, 1).reshape(v.shape)
                for k, v in flat.items()
            }
        else:
            self._train_inputs = flat
        divisor_metrics: dict[str, float] = {}
        if not empty_start:
            # The on-policy path reports host floats; the tensors are read once here.
            divisor_metrics = {k: float(v) for k, v in self._denominator_metrics().items()}
        metrics = {
            "rnd_error_mean": float(err.mean() if valid is None else err.sum() / valid.sum().clamp_min(1)),
            "rnd_reward_mean": float(bonus.mean() if valid is None else bonus.sum() / valid.sum().clamp_min(1)),
            **divisor_metrics,
        }
        return bonus, metrics

    def _denominator_metrics(self) -> dict[str, Tensor]:
        """The divisor under its mode's name — ``rnd_reward_std`` for the statistic of scored
        batches, ``rnd_return_std`` + ``rnd_return_mean`` for the return filter — as 0-dim
        tensors; ``{}`` without a running statistic. One naming for both entry points."""
        denom = self.reward_normalizer.denominator()
        if denom is None:
            return {}
        if self.reward_normalizer.scored_batch_statistic:
            return {"rnd_reward_std": denom.reshape(())}
        return_mean = self.reward_normalizer.return_mean()
        assert return_mean is not None
        return {"rnd_return_std": denom.reshape(()), "rnd_return_mean": return_mean}

    # ------------------------------------------------------------------
    # Predictor training
    # ------------------------------------------------------------------

    def prepare_training_batch(self, data: dict[str, Tensor], *, valid: Tensor | None = None) -> None:
        """Re-cache augmented raw rows without advancing the bonus observation statistics."""
        flat, lead = self._flatten(self._assemble_next_obs(data))
        flat = self._masked_inputs(flat, valid)
        if valid is not None:
            flat[self.VALID_KEY] = valid.reshape(-1)
        if len(lead) == 2:
            t_len, n_envs = lead
            self._train_inputs = {
                key: value.reshape(t_len, n_envs, *value.shape[1:])
                .transpose(0, 1).reshape(value.shape)
                for key, value in flat.items()
            }
        else:
            self._train_inputs = flat

    def train_rows(self, idx: Tensor | slice) -> dict[str, Tensor]:
        """Rows ``idx`` of the cached next-obs stream, for :meth:`train_step`.

        ``idx`` is the algorithm's minibatch index set into the flat ``(T·N, ·)`` rollout — the
        same partition, shuffling, and epoch structure the policy trains with (rsl_rl's
        arrangement). The gather runs on the host side of the schedule: the cache is a fresh
        tensor per update, which a recorded step could not read.
        """
        if self._train_inputs is None:
            raise RuntimeError(
                "RND.train_rows() called without a preceding "
                "score_rollout() — there are no fresh inputs to train on.")
        return {k: v[idx] for k, v in self._train_inputs.items()}

    def whole_minibatch(self, idx: Tensor | slice, parts: int) -> dict[str, Tensor]:
        """The per-row loss weights of the minibatch at rows ``idx`` of the cached stream, for
        its ``parts`` micro-batches: the keep-mask drawn once over all of it -- the draw the
        step makes on a minibatch taken whole -- over the count of the rows kept in all of it,
        divided among the micro-batches, whose losses the optimizer step weights ``1 / parts``.
        The micro-batches' losses then sum to the minibatch's mean over its kept rows however
        few of them one holds.

        Returns:
            ``{LOSS_WEIGHT_KEY: weights}``, one weight per row of ``idx`` (R,), zero on a row
            that is not kept.
        """
        if self._train_inputs is None:
            raise RuntimeError(
                "RND.whole_minibatch() called without a preceding "
                "score_rollout() — there are no fresh inputs to train on."
            )
        column = self._train_inputs[self.obs_keys[0]]
        # How many rows ``idx`` takes; a slice's count is its range over the column's length.
        rows = idx.numel() if isinstance(idx, Tensor) else len(range(*idx.indices(len(column))))
        valid = self._train_inputs.get(self.VALID_KEY)  # absent when every row is valid
        # The step's own draw (_keep_mask), so that a cut minibatch keeps the rows the whole
        # one would. It reads a per-row tensor's shape and device alone, and no loss row
        # exists before the forward: an empty one of the minibatch's rows stands in.
        mask = self._keep_mask(
            torch.empty(rows, device=column.device), None if valid is None else valid[idx]
        )
        return {self.LOSS_WEIGHT_KEY: mask / (torch.clamp(mask.sum(), min=1.0) / parts)}

    def train_step(self, rows: dict[str, Tensor]) -> dict[str, Tensor]:
        """One predictor step on ``rows`` (:meth:`train_rows`) through the module's bound optimizer
        step -- ``rnd_opt_step`` (:meth:`predictor_loss`), the body the off-policy path steps too, so
        eager, compiled and recorded runs train one body. Returns the step's metrics
        (``rnd_predictor_loss``) for the caller's accumulator."""
        if self.rnd_opt_step is None:
            raise RuntimeError(
                "RND.train_step() needs the module's optimizer step, which the owning algorithm binds "
                "(Algorithm._bind_optimizer_steps; a bare module binds it with "
                "dex_rl.core.optimizer_step.bind_optimizer_steps)."
            )
        metrics, _ = self.rnd_opt_step(rows)
        return metrics

    def _keep_mask(self, per_sample: Tensor, valid: Tensor | None) -> Tensor:
        """The loss rows a minibatch keeps, one 0/1 float per row of ``per_sample`` (R,), read
        for its shape and device alone: the Bernoulli keep-mask, and none of the rows ``valid``
        (R,) excludes."""
        # Bernoulli keep-mask on loss rows (redrawn per minibatch): holds the
        # predictor's effective batch constant as env count scales, so novelty
        # doesn't decay faster than the policy can exploit it.
        if self.update_proportion == 1.0:  # construction rejects anything outside (0, 1]
            # Every row kept: the mask is the constant one and only the draw is skipped -- a
            # ``torch.rand`` on a module-owned generator cannot be traced (Dynamo breaks the
            # compiled graph at it), so the predictor step only compiles through here when the
            # mask is a constant. The arithmetic of the loss stays shared: ``per_sample.mean()``
            # is not it on CUDA (torch multiplies by the reciprocal there, an ulp off the division
            # for a non-power-of-two batch) nor on an empty batch (NaN, where the clamp gives 0).
            mask = torch.ones_like(per_sample)
        else:
            mask = (torch.rand(per_sample.shape, generator=self._mask_rng,
                               device=per_sample.device)
                    < self.update_proportion).float()
        if valid is not None:
            mask = torch.where(valid, mask, 0.0)
        return mask

    def _predictor_loss(
        self,
        normed_flat: dict[str, Tensor],
        *,
        valid: Tensor | None = None,
        weight: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """The predictor's masked loss on whitened flat rows, and the target's
        embedding of them (frozen, so a caller scoring the same rows need not
        recompute it). ``weight`` (R,) is a micro-batch's: its rows of the keep-mask over the
        kept-row count of its whole minibatch (:meth:`whole_minibatch`), in place of a mask and
        a count of its own."""
        with torch.no_grad():
            t_emb = self.target(dict(normed_flat))[self._out_key]
        p_emb = self.net(dict(normed_flat))[self._out_key]
        per_sample = (t_emb - p_emb).pow(2).mean(dim=-1)
        if weight is not None:
            if valid is not None:
                per_sample = torch.where(valid, per_sample, 0.0)
            return (per_sample * weight).sum(), t_emb
        mask = self._keep_mask(per_sample, valid)
        # sum/max(count, 1) keeps it a mean over kept rows.
        if valid is not None:
            per_sample = torch.where(valid, per_sample, 0.0)
        loss = (per_sample * mask).sum() / torch.clamp(mask.sum(), min=1.0)
        return loss, t_emb

    # ------------------------------------------------------------------
    # Off-policy entry
    # ------------------------------------------------------------------

    def score_batch(self, obs: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """Predictor step on ``obs`` first, then its rows' error under the stepped
        predictor — URL Benchmark's ``update_rnd(obs)`` then ``compute_intr_reward(obs)``.
        Under ``reward_std`` the divisor advances from exactly these errors — merged across
        ranks, so every rank divides by one statistic — before dividing; under
        ``return_std`` it is read as :meth:`advance_stats` left it. Obs whitening never
        moves here. The step is ``rnd_opt_step`` (:meth:`predictor_loss`), so eager, compiled and
        recorded runs step and score one body; the bonus is computed here, under the stepped
        predictor, from the step's context."""
        if not self._stats_advanced:
            raise RuntimeError(
                "RND.score_batch() called before any statistics were recorded — run "
                "advance_stats() on fresh rows first.")
        if self.rnd_opt_step is None:
            raise RuntimeError(
                "RND.score_batch() needs the module's optimizer step, which the owning off-policy "
                "algorithm binds (Algorithm._bind_optimizer_steps; a bare module binds it with "
                "dex_rl.core.optimizer_step.bind_optimizer_steps); the on-policy path trains the "
                "predictor through train_rows / train_step instead."
            )
        metrics, ctx = self.rnd_opt_step(obs)
        with torch.autocast(ctx["normed"][self.obs_keys[0]].device.type, enabled=False):
            # The same rows' error under the stepped predictor; the frozen target's embedding is
            # the step's own.
            err = self._error(ctx["normed"], ctx["target_emb"]).reshape(ctx["lead"])
            if self.reward_normalizer.scored_batch_statistic:
                self.reward_normalizer.update_stats(err, torch.zeros((), device=err.device))
                # Each rank advanced from its own batch; the divisor every rank divides by is
                # the merged one (a delta-snapshot merge, three small all-reduces per gradient
                # step; a no-op outside a process group, like every merge here).
                self.reward_normalizer.merge_across_ranks(self.dist)
            bonus = self.reward_normalizer.normalize(err)
        return bonus, {
            **metrics,
            "rnd_error_mean": err.mean(),
            "rnd_reward_mean": bonus.mean(),
            **self._denominator_metrics(),
        }

    @optimizer_step(
        "rnd",
        optimizer="optimizer",
        amp="amp",
        scaler="_scaler",
        clip=False,
        generators=("_mask_rng",),
        extra_state=("reward_normalizer",),
    )
    def predictor_loss(
        self, obs: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor], dict[str, Any]]:
        """The predictor step's loss on ``obs`` (any leading shape) -- the sampled batch on the
        off-policy path (:meth:`score_batch`), a minibatch's rows of the cached stream on the
        on-policy one (:meth:`train_step`): the masked squared embedding error of the whitened
        rows against the frozen target. fp32 whatever the algorithm's autocast -- the bonus is a
        variance-scale quantity and the nets are small. References leave the predictor unclipped
        (``clip=False``). The context carries what :meth:`score_batch` needs for the bonus; the
        keep-mask generator and the reward statistic are declared so a recording registers the
        one and puts the other back after its warm-up."""
        with torch.autocast(next(iter(obs.values())).device.type, enabled=False):
            flat, lead = self._flatten(obs)
            valid = obs.get(self.VALID_KEY)
            valid = None if valid is None else valid.reshape(-1)
            flat = self._masked_inputs(flat, valid)
            normed = self.obs_normalizer.normalize(flat)
            loss, target_emb = self._predictor_loss(
                normed, valid=valid, weight=obs.get(self.LOSS_WEIGHT_KEY)
            )
        return (
            loss,
            {"rnd_predictor_loss": loss.detach()},
            {"normed": normed, "target_emb": target_emb, "lead": lead},
        )

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        """Everything that defines the bonus function: both graphs and both normalizers."""
        return {
            "target": self.target.state_dict(),
            "predictor": self.predictor.state_dict(),
            "obs_normalizer": self.obs_normalizer.state_dict(),
            "reward_normalizer": self.reward_normalizer.state_dict(),
            # Predictor sampling must not perturb the algorithm's shuffle stream.
            "mask_rng": self._mask_rng.get_state(),
            "mask_rng_backend": self._mask_rng.device.type,
            "constant_obs_checks_remaining": self._constant_obs_checks_remaining,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict` output in place on the existing graphs and normalizers,
        then re-derive the ``score`` guard from the restored obs count."""
        checks_remaining = (_CONSTANT_OBS_STARTUP_MERGES if self.dist.backend is None
                            else state["constant_obs_checks_remaining"])
        self.target.load_state_dict(state["target"])
        self.predictor.load_state_dict(state["predictor"])
        self.obs_normalizer.load_state_dict(state["obs_normalizer"])
        # RewardNormalizer.load_state_dict owns the collector-size tolerance (the per-env
        # return accumulator stays fresh; everything else is strict) for every owner.
        self.reward_normalizer.load_state_dict(state["reward_normalizer"])
        # Old checkpoints omitted this stream. Distributed restores retain each
        # rank's constructor-seeded stream rather than cloning rank 0's draws.
        # A host restores joiners before admission, when rank/size are unavailable.
        if "mask_rng" in state and self.dist.backend is None and self.dist.world_size == 1:
            self._restore_mask_rng(state["mask_rng"], state.get("mask_rng_backend"))
        # Joiners inherit the cohort's collective phase. Ordinary resumes rebuild
        # the data plane, so validate its wiring again even for an old checkpoint.
        self._constant_obs_checks_remaining = checks_remaining
        # A restored count decides the guard (one host read here), so a resumed module scores
        # without a fresh advance and a never-advanced state keeps refusing.
        self._stats_advanced = False
        self._attest_stats()

    def _restore_mask_rng(self, saved_state: Tensor, backend: str | None) -> None:
        saved_state = saved_state.cpu()
        if saved_state.dtype != torch.uint8 or saved_state.ndim != 1:
            raise ValueError("RND mask_rng must be a one-dimensional uint8 RNG state")
        if backend is None:
            # Untagged checkpoints used either CPU MT19937 or CUDA's two
            # uint64 values (seed and Philox offset), always serialized on CPU.
            backend = "cuda" if saved_state.numel() == 16 else "cpu"
        current_backend = self._mask_rng.device.type
        if backend == current_backend:
            self._mask_rng.set_state(saved_state)
            return
        # Validate the source format before migrating, so corruption cannot
        # silently become a fresh RNG stream. CPU validation needs no CUDA runtime.
        if backend == "cpu":
            torch.Generator(device="cpu").set_state(saved_state)
        elif backend != "cuda" or saved_state.numel() != 16:
            raise ValueError(f"Unsupported RND mask_rng state for backend {backend!r}")
        # MT19937 and Philox cannot share a stream position. Hash the complete
        # saved state so each checkpoint deterministically seeds a native stream.
        digest = hashlib.sha256(saved_state.numpy().tobytes()).digest()
        self._mask_rng.manual_seed(int.from_bytes(digest[:8], byteorder="little"))
        logging.getLogger(__name__).warning(
            "RND mask RNG backend changed from %s to %s; seeded a native stream "
            "from the checkpoint state (exact continuation requires the same backend)",
            backend,
            current_backend,
        )

    def validate_configured_optimizer_lr(self) -> float:
        """Validate predictor LR reapplication without changing its optimizer."""
        return validate_configured_optimizer_lr(None, self._configured_optimizer_lr)

    def reapply_configured_optimizer_lr(self) -> float:
        """Restore the configured predictor LR after donor-state loading."""
        return reapply_configured_optimizer_lr(
            self.optimizer,
            scheduler=None,
            lr=self._configured_optimizer_lr,
        )

    def networks(self) -> dict[str, nn.Module]:
        """Learner-only nets under their ``rnd_*`` names; never IPC-shared."""
        return {"rnd_target": self.target, "rnd_predictor": self.predictor}

    def extra_tensor_specs(self) -> list[TensorSpec]:
        """One per-batch ``terminal_<key>`` boundary slot per curiosity key, so the next-obs
        stream has its horizon-end row.
        """
        return [TensorSpec(f"terminal_{k}", spec.shape, dtype=spec.dtype,
                           per_timestep=False)
                for k, spec in self.obs_specs.items()]

    def summary(self) -> str:
        """One-line setup summary: weight, obs keys, keep-mask proportion, predictor gating and
        reward normalization.
        """
        return (f"RND  weight={self.weight}  obs_keys={self.obs_keys}  "
                f"update_proportion={self.update_proportion}  "
                f"predictor_update={self.predictor_update}  "
                f"reward_norm={self.reward_normalizer.summary()}")
