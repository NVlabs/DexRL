"""Intrinsic-reward exploration modules — base contract and builder.

An exploration module turns observations stored in the rollout/replay buffer
into an intrinsic reward ("bonus") and trains whatever learned components it
owns with its own optimizer. Algorithms stay method-agnostic: they build the
module from ``algo_cfg.exploration`` (:meth:`Algorithm._init_exploration` →
:func:`build_exploration_module`), declare the buffer fields it asks for
(``obs_specs``, plus :meth:`IntrinsicRewardModule.extra_tensor_specs` on the
on-policy path), and call four methods:

- :meth:`~IntrinsicRewardModule.score_rollout` — on-policy: bonus for a fresh
  ``(T, N)`` rollout, computed learner-side right before GAE. Advances the
  module's normalizer statistics from those fresh rows first and caches the
  stream.
- :meth:`~IntrinsicRewardModule.train_rows` / :meth:`~IntrinsicRewardModule.train_step`
  — on-policy: the algorithm's minibatch rows of the cached stream (a host-side
  gather), then one training step on them through the module's bound optimizer
  step, called from inside the algorithm's epoch loop. A minibatch cut into
  micro-batches is first shown whole to
  :meth:`~IntrinsicRewardModule.whole_minibatch`.
- :meth:`~IntrinsicRewardModule.advance_stats` — off-policy, once per update
  when the rank's shard published rows: advance the statistics from the fresh,
  time-ordered ring rows, locally. :meth:`~IntrinsicRewardModule.merge_across_ranks`
  then folds them across ranks, once per update on every rank whatever its
  shard published, so the collectives never sit behind a per-shard test.
- :meth:`~IntrinsicRewardModule.score_batch` — off-policy, per gradient step:
  one training step on the sampled batch, then its bonus under the updated
  parameters. Abstract: every module implements it.

:meth:`~IntrinsicRewardModule.score` is the stat-free, shape-polymorphic read of
the bonus function — a probe for tests, diagnostics and evaluation; neither
training path calls it.

Off-policy path (SAC/TD3): once per update, feed the fresh, time-ordered ring
rows since the last update to ``advance_stats`` — the same fresh-rows
discipline the obs normalizers use; never replayed minibatches, which would
weight each transition's contribution by how often it is resampled. Per
gradient step, :meth:`~IntrinsicRewardModule.score_batch` trains the module on
the sampled transitions and returns their bonus under the just-updated
parameters, which the algorithm adds to the TD target's reward as
``weight * bonus`` — the replay ratio then sets the novelty decay pace, with
no epoch structure of its own. The bonus is non-stationary by design (it
decays as the module learns), so a bonus stored at collection time would
freeze stale novelty into the replay ring.

The ``algo_cfg.exploration`` block is type-dispatched like ``optimizer`` /
``lr_scheduler``: ``type`` is a dotted class path resolved through
:func:`~dex_rl.utils.imports.import_class` with this module's ABC as the
required base, so naming an unexpected class can never run its constructor.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.core.types import TensorSpec
from dex_rl.utils.weight_init import DEFAULT_WEIGHT_INIT

if TYPE_CHECKING:
    from dex_rl.utils.distributed import DistributedContext


class IntrinsicRewardModule(ABC):
    """Base contract for intrinsic-reward exploration methods (RND, ICM, …).

    Concrete modules own their networks, normalizers, and optimizer; the
    algorithm owns the mixing (``reward + weight * bonus``) and the call
    schedule. ``obs_specs`` names the buffer fields the module reads — a
    subset of the policy obs keys, ``critic_obs`` (the env's states group), or a
    dedicated env-exposed curiosity key.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        from dex_rl.core.plugin import register_builtin
        register_builtin(cls, IntrinsicRewardModule)      # bare-name selection for built-ins

    #: Optimizer over the module's learned components; ``None`` for methods
    #: with nothing to train (e.g. count-based bonuses).
    optimizer: torch.optim.Optimizer | None = None

    #: Which of the algorithm's minibatch epochs call :meth:`train_step`
    #: — read by the on-policy algorithm's gating, so it lives on the contract.
    #: ``first_epoch`` (default: one pass over the data) or ``every_epoch``.
    #: Ownership, stated once here: the key is the on-policy loop's. PPO
    #: requires it in the block (absent or null is refused); the off-policy
    #: family refuses a block that carries it (one training step per sampled
    #: batch, no epochs); a module builds without it and keeps this default,
    #: which nothing off-policy reads — so a run config never records a value
    #: its run does not honour. Modules with nothing to train ignore it.
    predictor_update: str = "first_epoch"

    def __init__(self, obs_specs: dict[str, TensorSpec], weight: float) -> None:
        """Bind the buffer fields the module reads and the mixing weight the algorithm applies;
        ``obs_specs`` must be non-empty, since a field nobody names is never filled.
        """
        if not obs_specs:
            raise ValueError(
                "exploration module requires non-empty obs_specs declaring the "
                "buffer fields it reads.")
        self.obs_specs = obs_specs
        self.obs_keys = list(obs_specs.keys())
        self.weight = float(weight)
        #: Resolved config block (runtime dims substituted); set by
        #: :func:`build_exploration_module` and written back into ``algo_cfg``
        #: so the serialized run config documents the effective settings.
        self.resolved_cfg: dict | None = None

    # ------------------------------------------------------------------
    # Buffer contract
    # ------------------------------------------------------------------

    def extra_tensor_specs(self) -> list[TensorSpec]:
        """Extra buffer slots the method needs the collector to fill.

        Default none. Next-obs methods (RND) declare ``terminal_<key>``
        per-batch boundary slots here for the on-policy path, which scores
        ``s_{t+1}`` of a whole-horizon batch and needs the horizon-end row; the
        off-policy path scores each sampled transition's own observation, which
        the ring holds, and declares none (``OffPolicy.tensor_specs`` does not
        read this).
        """
        return []

    def _assemble_next_obs(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        """``s_{t+1}`` stream per curiosity key: rows ``obs[1:T]`` plus the
        horizon-end boundary row ``terminal_<key>``.

        At done steps the next obs is the post-reset observation (Isaac Lab
        resets before computing obs) — scored unmasked, matching every RND
        reference on auto-resetting vectorized envs.
        """
        out: dict[str, Tensor] = {}
        for k in self.obs_keys:
            terminal_key = f"terminal_{k}"
            if terminal_key not in data:
                raise KeyError(
                    f"exploration: boundary obs {terminal_key!r} missing from the "
                    f"rollout data — the collector must fill the per-batch slot "
                    f"declared by extra_tensor_specs().")
            out[k] = torch.cat([data[k][1:], data[terminal_key].unsqueeze(0)], dim=0)
        return out

    # ------------------------------------------------------------------
    # Bonus computation + training
    # ------------------------------------------------------------------

    @abstractmethod
    def advance_stats(self, next_obs: dict[str, Tensor]) -> None:
        """Advance normalizer statistics from fresh, time-ordered rows
        (``(T, N, *feature)`` per key) and merge them across ranks.

        Ordered rows are a hard requirement, not a convention: per-env
        accumulators (e.g. a discounted-return filter) are meaningless on a
        flat batch, so implementations reject one rather than broadcast.
        ``score`` is the stat-free entry for sampled/flat data.
        """

    @abstractmethod
    def score(self, obs: dict[str, Tensor]) -> Tensor:
        """Stat-free, no-grad bonus with current statistics and parameters.

        Accepts any leading shape (``(B, *feature)`` or ``(T, N, *feature)``)
        and returns the bonus with the feature dims consumed.
        """

    @abstractmethod
    def score_rollout(self, data: dict[str, Tensor],
                      fresh: Tensor | None = None, *,
                      valid: Tensor | None = None) -> tuple[Tensor, dict[str, float]]:
        """On-policy entry: advance stats from the rollout's fresh rows,
        return the bonus over the batch's leading dims plus diagnostics, and
        cache the stream :meth:`train_rows` reads. ``fresh`` is the
        algorithm's fresh-row mask over those dims; ``None`` means every row
        is fresh. A batch may hold several ``num_envs``-wide rounds. ``valid`` excludes
        unobservable endpoints from bonus, statistics and predictor training while elapsed
        decisions still advance the return filter's clock."""

    def prepare_training_batch(self, data: dict[str, Tensor], *, valid: Tensor | None = None) -> None:
        """Rebuild predictor samples for an adapted batch without advancing statistics."""
        raise NotImplementedError(f"{type(self).__name__} does not support adapted training batches")

    @abstractmethod
    def train_rows(self, idx: Tensor | slice) -> dict[str, Tensor]:
        """Rows ``idx`` of the cached :meth:`score_rollout` stream: the inputs of one
        :meth:`train_step`. The gather is the schedule's (host side), so that a recorded
        step reads only what it is handed."""

    def whole_minibatch(self, idx: Tensor | slice, parts: int) -> dict[str, Tensor]:
        """What the training step defines over a whole minibatch -- the rows ``idx`` of the
        cached stream, which the schedule cuts into ``parts`` micro-batches -- computed on the
        host before the cut: step inputs with one entry per row of ``idx`` (a draw made once
        per minibatch, a count of the rows it keeps), of which the schedule adds each
        micro-batch's rows to its :meth:`train_rows`. Default: none, as a mean over rows needs."""
        return {}

    @abstractmethod
    def train_step(self, rows: dict[str, Tensor]) -> dict[str, Tensor]:
        """One training step on ``rows`` (:meth:`train_rows`) on the module's own optimizer,
        through its bound ``@optimizer_step`` -- the algorithm runs it as a step of its own
        inside the minibatch loop, gated by :attr:`predictor_update`. Returns the step's
        0-dim device metrics for the caller's accumulator."""

    @abstractmethod
    def score_batch(self, obs: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """Off-policy entry: one training step on the sampled batch ``obs``, then
        the bonus of those same rows under the updated parameters.

        ``obs`` may carry any leading shape (``(B, *feature)`` or
        ``(B, T, *feature)``); the bonus has the feature dims consumed. The
        metrics are 0-dim device tensors (no host reads — this runs once per
        gradient step). Statistics defined on scored batches advance here; the
        obs statistics never do (see :meth:`advance_stats`)."""

    def merge_across_ranks(self, *, startup_check: bool = True) -> None:
        """Fold the module's statistics across DDP ranks. The off-policy algorithm calls it
        once per update on every rank, after :meth:`advance_stats` ran on the ranks whose
        shard published rows: a rank with nothing fresh still joins the collectives with a
        zero delta, and a rank that could not advance learns from the merge that statistics
        exist. Membership-only merges pass ``startup_check=False`` on every rank to
        preserve startup diagnostic budgets. Default: nothing to merge (a module
        with no cross-rank state)."""

    def validate_membership_change(self) -> None:
        """Opt in explicitly when every trained module can rebuild its reducer."""
        raise ValueError(f"{type(self).__name__} does not support membership changes")

    def rewrap_distributed(self) -> None:
        """Rebuild owned reducers without replacing model or optimizer storage."""
        raise NotImplementedError(f"{type(self).__name__} does not support membership changes")

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @abstractmethod
    def state_dict(self) -> dict:
        """Full module state — everything that defines the bonus function
        (frozen nets, normalizer statistics) plus the learned components."""

    @abstractmethod
    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict` output."""

    def validate_configured_optimizer_lr(self) -> float | None:
        """Validate PBT LR reapplication without mutation; absent for optimizerless methods."""
        return None

    def reapply_configured_optimizer_lr(self) -> float | None:
        """Reapply a PBT recipient's configured LR after donor restore.

        Exploration methods without a trainable optimizer may keep this
        default no-op. Methods with an optimizer override it so algorithms can
        restore every owned LR through one generic lifecycle call.
        """
        return None

    @abstractmethod
    def networks(self) -> dict[str, nn.Module]:
        """Learner-only networks, for :meth:`Algorithm.networks` enumeration.
        Never included in ``networks_for_sharing`` — nothing here runs at
        rollout."""

    @classmethod
    @abstractmethod
    def from_config(cls, cfg: dict, *, num_envs: int, gamma: float, device: str,
                    dist_ctx: "DistributedContext | None" = None,
                    ) -> "IntrinsicRewardModule":
        """Construct from the resolved ``algo_cfg.exploration`` block."""

    def summary(self) -> str:
        """One-line description for the training-setup printout (``utils.logger``); subclasses
        extend it with their own knobs.
        """
        return f"{type(self).__name__}  weight={self.weight}  obs_keys={self.obs_keys}"


def _resolve_exploration_cfg(cfg: dict, algo_cfg: dict) -> dict:
    """Substitute runtime dims into the exploration block and fill ``???``.

    dex-rl's ``resolve_env_info`` resolves ``algo_cfg`` with the block in it and
    fills these specs; a host whose resolve flow does not (a custom
    ``resolve_env_info``) reaches here with them unresolved, so this runs the same
    resolution scoped to the block, rooted at the runtime dims ``algo_cfg``
    already carries (``obs_shape`` / ``action_shape`` / ``critic_obs_shape`` /
    ``obs_keys_shapes`` / ``env_obs_shapes``, written by ``resolve_env_info``).
    Every declared obs key must resolve to a collectable buffer field — a
    policy obs key, ``critic_obs``, or an env-exposed key — else this raises.
    """
    from omegaconf import OmegaConf, open_dict

    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)

    if not cfg.get("obs_specs"):
        raise ValueError(
            "algo_cfg.exploration must declare non-empty obs_specs naming the "
            "buffer fields the module reads, e.g. obs_specs: {critic_obs: '???'}.")

    root: dict = {"exploration": cfg}
    obs_shape = tuple(algo_cfg.get("obs_shape") or ())
    if obs_shape:
        root["obs_dim"] = int(obs_shape[0])
    action_shape = tuple(algo_cfg.get("action_shape") or ())
    if action_shape:
        root["action_dim"] = int(action_shape[0])
    critic_obs_shape = algo_cfg.get("critic_obs_shape")
    if critic_obs_shape:
        root["critic_obs_dim"] = int(tuple(critic_obs_shape)[0])
    if "num_envs" in algo_cfg:
        root["num_envs"] = algo_cfg["num_envs"]

    # Keys the collector can actually fill, with their shapes: every
    # env-exposed key, the policy obs keys, and critic_obs when the env has a states group.
    known_shapes: dict[str, tuple] = {}
    for k, v in (algo_cfg.get("env_obs_shapes") or {}).items():
        known_shapes[k] = tuple(v)
    for k, v in (algo_cfg.get("obs_keys_shapes") or {}).items():
        known_shapes[k] = tuple(v)
    if critic_obs_shape:
        known_shapes["critic_obs"] = tuple(critic_obs_shape)

    conf = OmegaConf.create(root)
    with open_dict(conf):
        for k in list(conf.exploration.obs_specs.keys()):
            if OmegaConf.is_missing(conf.exploration.obs_specs, k):
                if k not in known_shapes:
                    raise ValueError(
                        f"exploration.obs_specs declares {k!r} with ??? but no shape "
                        f"is known for it. Known keys: {sorted(known_shapes)}. On "
                        f"config paths that don't fill algo_cfg.env_obs_shapes "
                        f"(e.g. a downstream project's custom resolve), declare the shape explicitly.")
                conf.exploration.obs_specs[k] = {
                    "shape": list(known_shapes[k]), "dtype": "float32"}
        # ${exploration_obs_dim} = flat sum over the (now filled) obs_specs —
        # the concat dim a multi-key curiosity graph needs for its input_dim,
        # which no global runtime dim provides. Computed here (in code) so
        # configs never restate per-key env dims.
        total = 0
        for k in conf.exploration.obs_specs:
            shape = conf.exploration.obs_specs[k]["shape"]
            dim = 1
            for extent in shape:
                dim *= int(extent)
            total += dim
        conf["exploration_obs_dim"] = total

    resolved: dict = OmegaConf.to_container(
        conf.exploration, resolve=True, throw_on_missing=True)

    for k, spec in resolved["obs_specs"].items():
        if k not in known_shapes:
            raise ValueError(
                f"exploration.obs_specs key {k!r} is not a policy obs key, "
                f"'critic_obs', or an env-exposed key — the collector would never "
                f"fill it and the module would score zeros. Known keys: "
                f"{sorted(known_shapes)}.")
        if tuple(spec["shape"]) != known_shapes[k]:
            raise ValueError(
                f"exploration.obs_specs[{k!r}] shape {tuple(spec['shape'])} does "
                f"not match the stored field's shape {known_shapes[k]}.")
    # ``weight_init`` (dex_rl.utils.weight_init) defaults here, in the block that is
    # written back into the run config, so the snapshot records the effective value.
    resolved.setdefault("weight_init", DEFAULT_WEIGHT_INIT)
    return resolved


def exploration_passthrough_keys(algo_cfg: dict) -> list[str]:
    """Per-key env fields the exploration module reads — passthrough candidates.

    The env may emit an exploration key per-key (e.g. a clean privileged term)
    while ``ObsConfig.extract`` keeps only the policy group — the states group
    survives solely as the critic_obs concat. Train scripts hand this list to
    ``TrainingEnv(passthrough_keys=...)``, which decides against its **resolved**
    obs config which keys actually need forwarding: the caller's view of
    ``obs_groups`` can be ``None`` while ``TrainingEnv`` auto-detects groups and
    applies the filter anyway. Derived from ``exploration.obs_specs`` (the
    single source); ``critic_obs`` is excluded — not a per-key env field.
    """
    expl = algo_cfg.get("exploration")
    if not expl:
        return []
    if "obs_specs" not in expl:
        raise ValueError(
            "algo_cfg.exploration must declare obs_specs naming the buffer "
            "fields the module reads.")
    return [k for k in expl["obs_specs"] if k != "critic_obs"]


def build_exploration_module(
    cfg: dict,
    *,
    algo_cfg: dict,
    num_envs: int,
    gamma: float,
    device: str,
    dist_ctx: "DistributedContext | None" = None,
) -> IntrinsicRewardModule:
    """Build the configured exploration module from ``algo_cfg.exploration``.

    ``type`` is required and must be a dotted path to an
    :class:`IntrinsicRewardModule` subclass; the base check runs before the
    class is instantiated. ``gamma`` is the algo discount — the single source
    for any discounted-return statistics the module keeps.
    """
    if "type" not in cfg:
        raise ValueError(
            "algo_cfg.exploration requires 'type' — a built-in name such as 'RND' or a "
            "dotted class path such as 'dex_rl.algos.exploration.rnd.RND'.")
    resolved = _resolve_exploration_cfg(dict(cfg), algo_cfg)
    import dex_rl.algos.exploration.rnd  # noqa: F401  — registers the built-in's bare name
    from dex_rl.core.plugin import resolve_plugin_class
    cls = resolve_plugin_class(str(resolved["type"]), base=IntrinsicRewardModule,
                               block="algo_cfg.exploration")
    module = cls.from_config(resolved, num_envs=num_envs, gamma=gamma,
                             device=device, dist_ctx=dist_ctx)
    module.resolved_cfg = resolved
    return module
