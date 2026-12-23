"""Synchronous SAPG on top of native PPO: coefficient-conditioned actor/critic with
exploit-relabeled donor trajectories appended to each training batch."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import TypeAlias, TypedDict, cast

import torch
import torch.distributed as dist
from torch import Tensor

from dex_rl.algos.exploration.base import IntrinsicRewardModule
from dex_rl.algos.losses import AuxLossConfig
from dex_rl.algos.ppo import PPO
from dex_rl.algos.sapg.ladder import (
    SapgLadder,
    broadcast_global_donor_env_shards,
    broadcast_int_list,
    build_ladder,
    capture_rng_state,
    distributed_normalize_advantages,
    donor_block_count,
    donor_blocks_from_repeat_indices,
    restore_rng_state,
    sample_repeat_indices,
)
from dex_rl.algos.sapg.models import (
    SapgCoefficientEmbeddingBlock,
    SapgCoefficientLogStdBlock,
    SapgPlaybackPolicy,
    build_sapg_policy,
    validate_sapg_policy,
)
from dex_rl.algos.sapg.primitives import SapgMinibatchPlanner, SapgRunningNorm
from dex_rl.buffers import ReplayRules
from dex_rl.config import TrainingRunConfig
from dex_rl.core.buffer import Batch, Buffer
from dex_rl.core.losses import Loss
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import RolloutRecord, TensorSpec
from dex_rl.models.critics.critic import Critic
from dex_rl.models.factory import build_critic, restore_normalizers
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.action_chunks import chunk_gae_discounts
from dex_rl.utils.checkpoint import resolve_checkpoint
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.normalization import parse_normalization_cfg
from neural_blocks import BlockGraph

SapgConfigValue: TypeAlias = int | float | bool | str | list[float] | None


class SapgConfig(TypedDict):
    block_size: int
    expected_world_size: int
    embedding_dim: int
    entropy_coefficient_scale: float
    off_policy_ratio: float
    xrank: bool
    coefficient_ids: list[float]
    coefficients: list[float] | None


def _resolve_sapg_config(config: Mapping[str, SapgConfigValue]) -> SapgConfig:
    """Validate SAPG settings and its optional per-collector coefficient list.

    Raises:
        ValueError: A key is unknown, a required field is absent, or a value is invalid.
    """
    keys = SapgConfig.__required_keys__
    unknown = config.keys() - keys
    if unknown:
        raise ValueError(f"sapg has unknown configuration keys: {sorted(unknown)}")
    missing = keys - {"coefficients"} - config.keys()
    if missing:
        raise ValueError(f"sapg is missing required configuration keys: {sorted(missing)}")
    resolved = dict(config)
    resolved.setdefault("coefficients", None)
    for key in ("block_size", "expected_world_size", "embedding_dim"):
        value = resolved[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"sapg.{key} must be a positive integer")
    for key in ("entropy_coefficient_scale", "off_policy_ratio"):
        value = resolved[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"sapg.{key} must be finite and nonnegative")
    donor_block_count(1, cast(float, resolved["off_policy_ratio"]))
    if type(resolved["xrank"]) is not bool:
        raise ValueError("sapg.xrank must be boolean")
    ids = resolved["coefficient_ids"]
    if (
        not isinstance(ids, list)
        or not ids
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in ids
        )
    ):
        raise ValueError("sapg.coefficient_ids must be a nonempty list of finite numbers")
    return cast(SapgConfig, resolved)


class SapgEntropyLoss(Loss):
    consumes = ("entropy", "sapg_entropy_coefficient")
    produces = ("sapg_entropy",)

    def compute(
        self, entropy: Tensor, sapg_entropy_coefficient: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        return -(entropy * sapg_entropy_coefficient).mean(), {
            "sapg_entropy": entropy.detach().mean()
        }


class SapgRolloutPolicy(RolloutPolicy):
    """Inject coefficient IDs after observation clipping and before model inference."""

    def __init__(self, policy: ComposedPolicy, critic: Critic, ladder: SapgLadder) -> None:
        super().__init__(policy, critic=critic)
        self.raw_obs_clip: float | None = None
        self.coefficients = ladder.local_block_ids.unsqueeze(-1)

    def transform_obs(self, obs: dict[str, Tensor]) -> dict[str, Tensor]:
        return {**obs, "sapg_coefficient": self.coefficients}

    def act(self, obs: dict[str, Tensor], critic_obs: Tensor | None = None) -> RolloutRecord:
        if critic_obs is None:
            raise ValueError("SAPG requires privileged critic observations")
        return super().act(
            obs,
            critic_obs=(
                critic_obs.clamp(-self.raw_obs_clip, self.raw_obs_clip)
                if self.raw_obs_clip is not None
                else critic_obs
            ),
        )

    def estimate_value(self, obs: dict[str, Tensor], critic_obs: Tensor | None = None) -> Tensor:
        if critic_obs is None:
            raise ValueError("SAPG requires privileged critic observations at the rollout boundary")
        return super().estimate_value(
            obs,
            (
                critic_obs.clamp(-self.raw_obs_clip, self.raw_obs_clip)
                if self.raw_obs_clip is not None
                else critic_obs
            ),
        )


class SAPG(PPO):
    """Use GAE for on-policy rows and one-step TD for exploit-relabeled donors.

    Donor bootstrap values, baselines and clipping anchors are evaluated under
    the exploit coefficient before the critic update. Acting log probabilities
    remain the importance-sampling denominator; on-policy rows retain GAE.
    """

    # Ladder partitions and collectives require the original fixed cohort.
    supports_membership_change = False
    supports_distributed_resume: bool = True
    EXTRA_CONFIG_KEYS = frozenset({"sapg"})

    def __init__(
        self,
        policy: ComposedPolicy,
        buffer: Buffer | None,
        cfg: dict,
        critic: BlockGraph | None = None,
        critic_cfg: dict | None = None,
        aux_spec: list[AuxLossConfig] | None = None,
        dist_ctx: DistributedContext | None = None,
        num_updates: int = 0,
        *,
        rollout_horizon: int | None = None,
    ) -> None:
        resolved = _resolve_sapg_config(cfg["sapg"])
        cfg["sapg"] = resolved
        self.sapg_cfg = copy.deepcopy(resolved)
        self._checkpoint_rank_rng: list[dict[str, object]] | None = None
        self._checkpoint_rng_update: int | None = None
        context = dist_ctx or DistributedContext(device=cfg["device"])
        spec = self.sapg_cfg
        if context.world_size != spec["expected_world_size"]:
            raise ValueError("SAPG runtime world size differs from the frozen configuration")
        if spec["xrank"] and (context.world_size <= 1 or not dist.is_initialized()):
            raise ValueError("SAPG xrank requires an initialized distributed process group")
        if spec["xrank"] and spec["block_size"] % context.world_size:
            raise ValueError("SAPG donor block must divide evenly across ranks")
        if critic is None or critic_cfg is None or critic_cfg.get("amp") is not False:
            raise ValueError("SAPG requires an explicitly FP32 central critic")
        if aux_spec:
            raise ValueError("SAPG does not support auxiliary prediction heads")
        validate_sapg_policy(policy)
        self.ladder = build_ladder(
            num_envs=cfg["num_envs"],
            block_size=spec["block_size"],
            entropy_coefficient_scale=spec["entropy_coefficient_scale"],
            world_size=context.world_size,
            global_rank=context.global_rank,
            xrank=spec["xrank"],
            device=cfg["device"],
            coefficients=spec["coefficients"],
        )
        expected = self.ladder.global_coefficient_ids
        if not torch.equal(expected, torch.tensor(spec["coefficient_ids"], device=expected.device)):
            raise ValueError("SAPG coefficient table differs from the runtime block topology")
        for blocks in (policy.blocks, critic.blocks):
            for block in blocks.values():
                if isinstance(block, (SapgCoefficientEmbeddingBlock, SapgCoefficientLogStdBlock)):
                    if (
                        isinstance(block, SapgCoefficientEmbeddingBlock)
                        and block.cfg.embedding_dim != spec["embedding_dim"]
                    ):
                        raise ValueError("Model embedding_dim differs from the SAPG configuration")
                    if block.cfg.num_blocks != self.ladder.num_global_blocks:
                        raise ValueError("Model block table differs from the SAPG ladder")
        super().__init__(
            policy,
            buffer,
            cfg,
            critic=critic,
            critic_cfg=critic_cfg,
            aux_spec=aux_spec,
            dist_ctx=context,
            num_updates=num_updates,
            rollout_horizon=rollout_horizon,
        )
        if (
            self.exploration is not None
            and type(self.exploration).prepare_training_batch
            is IntrinsicRewardModule.prepare_training_batch
        ):
            raise ValueError(
                f"SAPG exploration {type(self.exploration).__name__} must implement "
                "prepare_training_batch for donor-augmented updates"
            )
        if self.critic.is_recurrent or self.rollout_horizon != self.seq_length:
            raise ValueError(
                "SAPG currently requires a feed-forward critic and one full-horizon BPTT window"
            )
        if (
            self._use_target
            or self.policy_update_after
            or ReplayRules.from_config(cfg["replay"]).retaining
        ):
            raise ValueError(
                "SAPG requires fresh synchronous PPO without target lag or policy warm-up"
            )
        if not isinstance(self.planner, SapgMinibatchPlanner) or not isinstance(
            self.critic.planner, SapgMinibatchPlanner
        ):
            raise ValueError(
                "SAPG requires fixed-order tail-absorbing planners for actor and critic"
            )
        if self.entropy_coef != 0:
            raise ValueError(
                "SAPG requires algo_cfg.entropy_coef=0; use sapg.entropy_coefficient_scale"
            )
        if self.advantage_cross_rank != spec["xrank"]:
            raise ValueError("normalization.advantage.cross_rank must match sapg.xrank")
        if self.advantage_scope != "rollout" or not self.normalize_advantage:
            raise ValueError("SAPG requires rollout-wide sample-variance advantage normalization")
        if self.normalize_value:
            self.policy.set_value_normalizer(
                SapgRunningNorm((1,), clip=self.value_clip, initial_count=1.0)
                .to(self.device)
                .eval()
            )
        critic_dim = self.critic.obs_specs["critic_obs"].shape[0]
        if self.critic.normalize_input:
            self.critic.set_obs_normalizer(
                SapgRunningNorm((critic_dim,), clip=self.obs_clip, initial_count=1.0)
                .to(self.device)
                .eval()
            )
        self.rollout_policy = SapgRolloutPolicy(self.policy, self.critic, self.ladder)
        self.rollout_policy.discount = self.gamma
        self.rollout_policy.decision_horizon = self.decision_horizon
        self.rollout_policy.decision_seq_length = self.decision_seq_length
        self.rollout_policy.decision_snapshot_stride = self.decision_seq_length
        self._sapg_caches = {key: {} for key in ("flat", "flat_rnn", "seq", "seq_rnn")}
        self._augmentation_buffers: dict[str, Tensor] = {}
        self._sapg_rows = 0
        self._donor_blocks: list[int] = []

    def algo_tensor_specs(self) -> list[TensorSpec]:
        return [
            *super().algo_tensor_specs(),
            TensorSpec(
                "terminal_critic_obs",
                tuple(self.critic.obs_specs["critic_obs"].shape),
                per_timestep=False,
            ),
        ]

    def bind_buffer(self, buffer: Buffer) -> None:
        if buffer.replay_rules.retaining:
            raise ValueError("SAPG requires non-retaining rollout storage")
        super().bind_buffer(buffer)

    def _check_micro_batches(self, buffer: Buffer) -> None:
        """SAPG's planner absorbs the batch's tail into its last minibatch, whose size the
        donor-augmented batch decides, so no micro-batch size is known to cut it."""
        if self.micro_batch_size is not None or self.critic.micro_batch_size is not None:
            raise ValueError(
                "SAPG does not take micro_batch_size: its planner absorbs the tail of the "
                "donor-augmented batch into the last minibatch, which equal micro-batches need "
                "not cut. Drop algo_cfg.micro_batch_size and critic.micro_batch_size."
            )

    def _refuse_shorter_last_minibatch(self, buffer: Buffer) -> None:
        """Refuse multiple capture shapes after donor sharding and tail absorption."""
        spec = self.sapg_cfg
        donors = donor_block_count(self.ladder.num_global_blocks, spec["off_policy_ratio"])
        shard_size = spec["block_size"]
        if spec["xrank"]:
            shard_size //= self.dist.world_size
        windows = (buffer.batch_slots + donors * shard_size) * (
            buffer.T // self.decision_seq_length
        )
        for name, minibatch in (
            ("algo_cfg.minibatch_size", self.minibatch_size),
            ("critic.minibatch_size", self.critic.minibatch_size),
        ):
            chunk = max(minibatch // self.decision_seq_length, 1)
            # The SAPG planner absorbs a tail into its final batch. Fewer than
            # two chunks therefore produces one shape, even with a remainder.
            if windows // chunk <= 1 or windows % chunk == 0:
                continue
            raise ValueError(
                f"algo_cfg.cuda_graph: {name}={minibatch} cuts SAPG's donor-augmented "
                f"{windows} windows of {self.decision_seq_length} into different minibatch sizes "
                f"({chunk} and {chunk + windows % chunk}). Choose a size that divides "
                "the augmented window count or yields a single tail-absorbing batch."
            )

    @property
    def collection_passthrough_keys(self) -> list[str]:
        return [
            key for key in super().collection_passthrough_keys if key not in self.policy.obs_specs
        ]

    def prepare_early_stop_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        if not self.sapg_cfg["xrank"]:
            return metrics
        payload: list[dict[str, float] | None] = [metrics if self.dist.is_rank0 else None]
        dist.broadcast_object_list(payload, src=0)
        synchronized = payload[0]
        assert synchronized is not None
        return synchronized

    def _attach_obs_normalizer(self) -> None:
        super()._attach_obs_normalizer()
        normalizer = self.policy.obs_normalizer
        if normalizer is None or "sapg_coefficient" in normalizer.norms:
            raise ValueError("SAPG must normalize actor features but never the coefficient ID")
        for key, norm in normalizer.norms.items():
            normalizer.norms[key] = SapgRunningNorm(
                tuple(norm.mean.shape), clip=norm.clip, initial_count=1.0
            ).to(self.device)
        normalizer.eval()

    def register_losses(self) -> None:
        super().register_losses()
        self.losses.add(SapgEntropyLoss(name="entropy_loss", weight=1.0))

    def build_loss_context(self, batch: dict[str, Tensor], bus: dict[str, Tensor]) -> dict:
        context = super().build_loss_context(batch, bus)
        indices = batch["sapg_coefficient"].long().reshape(-1)
        context["sapg_entropy_coefficient"] = self.ladder.global_entropy_coefficients[
            indices
        ].reshape_as(context["entropy"])
        return context

    @torch.no_grad()
    def prepare_training_batch(self, batch: Batch, rewards: Tensor) -> Batch:
        if batch.N != self.num_envs:
            raise ValueError("SAPG accepts exactly one fresh local rollout")
        spec = self.sapg_cfg
        repeats = None
        if not spec["xrank"] or self.dist.is_rank0:
            repeats = sample_repeat_indices(self.ladder.num_global_blocks, spec["off_policy_ratio"])
        if spec["xrank"]:
            repeats = broadcast_int_list(repeats)
        donors = donor_blocks_from_repeat_indices(repeats)
        self._donor_blocks = donors
        boundary = set(self.buffer.declared_batch_keys)
        stored = batch.data["sapg_coefficient"]
        if not torch.equal(stored, stored[:1].expand_as(stored)):
            raise ValueError("SAPG coefficients must remain constant along each trajectory")
        donor_indices = {donor: (stored[0, :, 0] == donor).nonzero().flatten() for donor in donors}
        source_ranks = {}
        if spec["xrank"]:
            counts = {donor: indices.numel() for donor, indices in donor_indices.items()}
            all_counts = [None] * self.dist.world_size
            dist.all_gather_object(all_counts, counts)
            for donor in donors:
                owners = [rank for rank, count in enumerate(all_counts) if count[donor]]
                if len(owners) != 1 or all_counts[owners[0]][donor] != spec["block_size"]:
                    raise ValueError("Each donor band must have block_size rows on one collector")
                source_ranks[donor] = owners[0]
        elif any(indices.numel() != spec["block_size"] for indices in donor_indices.values()):
            raise ValueError("Each selected donor coefficient must have block_size rows")

        def select(value: Tensor, axis: int) -> Tensor:
            if spec["xrank"]:
                return broadcast_global_donor_env_shards(
                    value,
                    donors,
                    env_axis=axis,
                    block_size=spec["block_size"],
                    local_blocks=self.ladder.num_local_blocks,
                    target_rank=self.dist.global_rank,
                    world_size=self.dist.world_size,
                    donor_indices=donor_indices,
                    source_ranks=source_ranks,
                )
            return torch.cat(
                [value.index_select(axis, donor_indices[donor]) for donor in donors],
                dim=axis,
            )

        data = batch.data
        donor_size = spec["block_size"] // (self.dist.world_size if spec["xrank"] else 1)
        n = batch.N + len(donors) * donor_size
        order = torch.randperm(n).to(rewards.device)
        destination = order.argsort()

        def materialize(key: str, value: Tensor, selected: Tensor | None, axis: int) -> Tensor:
            # Write directly in the shared shuffled order: never concatenate a
            # full augmented batch and then allocate a second shuffled copy.
            shape = list(value.shape)
            shape[axis] = n
            out = self._augmentation_buffers.get(key)
            if (
                out is None
                or list(out.shape) != shape
                or out.dtype != value.dtype
                or out.device != value.device
            ):
                out = torch.empty(shape, dtype=value.dtype, device=value.device)
                self._augmentation_buffers[key] = out
            out.index_copy_(axis, destination[: batch.N], value)
            if selected is not None:
                out.index_copy_(axis, destination[batch.N :], selected)
            return out

        augmented = {}
        for key, value in data.items():
            if not isinstance(value, Tensor):
                augmented[key] = value
                continue
            axis = 0 if key in boundary else 1
            selected = select(value, axis) if donors else None
            if selected is not None:
                if key == "sapg_coefficient":
                    selected.fill_(self.ladder.num_global_blocks - 1)
            augmented[key] = materialize(key, value, selected, axis)
        donor_returns = donor_advantages = None
        if donors:
            donor_rows = destination[batch.N :]
            observations = augmented["critic_obs"].index_select(1, donor_rows)
            terminal_obs = augmented["terminal_critic_obs"].index_select(0, donor_rows)
            exploit_obs = torch.cat((observations, terminal_obs.unsqueeze(0)), dim=0)
            if self.rollout_policy.raw_obs_clip is not None:
                clip = self.rollout_policy.raw_obs_clip
                exploit_obs = exploit_obs.clamp(-clip, clip)
            coefficients = torch.full(
                (*exploit_obs.shape[:-1], 1),
                self.ladder.num_global_blocks - 1,
                dtype=torch.int64,
                device=exploit_obs.device,
            )
            exploit_values = self.critic.estimate(
                exploit_obs,
                self.policy.value_normalizer,
                inputs={"sapg_coefficient": coefficients},
            )
            donor_values, terminal_values = exploit_values[:-1], exploit_values[-1]
            augmented["value"].index_copy_(1, donor_rows, donor_values)
            augmented["terminal_value"].index_copy_(0, donor_rows, terminal_values)
            next_done = torch.cat((data["done"][1:], data["terminal_done"].unsqueeze(0)))
            decision_gamma, _, timeout_discount = chunk_gae_discounts(
                self.gamma, self.lam, self.action_chunk_size, data.get("action_valid_mask")
            )
            donor_timeout_discount = (
                self.gamma if timeout_discount is None else select(timeout_discount, 1)
            )
            donor_returns = (
                select(rewards, 1)
                + donor_timeout_discount * donor_values * select(data["truncated"], 1)
                + decision_gamma * exploit_values[1:] * (~select(next_done, 1)).float()
            )
            donor_advantages = donor_returns - donor_values
        self._returns = materialize("_sapg_returns", self._returns, donor_returns, 1)
        self._advantages = materialize("_sapg_advantages", self._advantages, donor_advantages, 1)
        self._sapg_rows = batch.T * n
        if self.exploration is not None:
            valid = self.exploration_validity(augmented)
            if valid is None:
                self.exploration.prepare_training_batch(augmented)
            else:
                self.exploration.prepare_training_batch(augmented, valid=valid)
        return Batch(augmented, batch.T, n, batch.device, self._sapg_caches, slots=None)

    def _prepare_training_data(self, data: dict[str, Tensor]) -> None:
        if self.sapg_cfg["xrank"]:
            self._advantages = distributed_normalize_advantages(self._advantages)
        else:
            self._advantages = (self._advantages - self._advantages.mean()) / (
                self._advantages.std() + 1e-8
            )
        self.normalize_advantage = False
        try:
            super()._prepare_training_data(data)
        finally:
            self.normalize_advantage = True

    def train_on(self, batch: Batch) -> dict[str, float]:
        result = super().train_on(batch)
        result["sapg_augmented_rows"] = float(self._sapg_rows)
        result["sapg_donor_blocks"] = float(len(self._donor_blocks))
        return result

    def validate_external_collection(self) -> None:
        raise ValueError("SAPG currently supports synchronous local collection only")

    def prepare_checkpoint(self) -> None:
        from dex_rl.utils.distributed import distributed_phase

        # Agree local capture errors before entering the gather collective.
        with distributed_phase(self.dist, "SAPG checkpoint RNG capture"):
            local_rng = capture_rng_state(cuda_device=self.device)
        self._checkpoint_rank_rng = self.dist.gather_object(local_rng)
        self._checkpoint_rng_update = self._update_count

    def checkpoint_state(self) -> dict:
        if self.dist.world_size == 1:
            rank_rng = [capture_rng_state(cuda_device=self.device)]
        else:
            rank_rng = self._checkpoint_rank_rng
            if rank_rng is None or self._checkpoint_rng_update != self._update_count:
                raise ValueError("SAPG checkpoint requires fresh all-rank prepare_checkpoint")
        state = super().checkpoint_state()
        state["sapg_contract"] = {
            "version": 3,
            "world_size": self.dist.world_size,
            "configuration": copy.deepcopy(self.sapg_cfg),
        }
        state["sapg_actor_scaler"] = self._scaler.state_dict()
        state["sapg_rank_rng"] = rank_rng
        return state

    def restore_training_state(self, state: dict) -> None:
        contract = state.get("sapg_contract", {})
        version = contract.get("version")
        if version == 2 and self.dist.world_size == 1:
            local_rng = state["sapg_process_rng"]
        elif version == 3:
            rank_rng = state.get("sapg_rank_rng")
            if (
                contract.get("world_size") != self.dist.world_size
                or not isinstance(rank_rng, list)
                or len(rank_rng) != self.dist.world_size
                or not all(isinstance(entry, Mapping) for entry in rank_rng)
            ):
                raise ValueError("SAPG checkpoint rank RNG topology mismatch")
            local_rng = rank_rng[self.dist.global_rank]
        else:
            raise ValueError("SAPG checkpoint training contract lacks compatible rank RNG state")
        if _resolve_sapg_config(contract["configuration"]) != self.sapg_cfg:
            raise ValueError("SAPG checkpoint training contract mismatch")
        super().restore_training_state(state)
        self._scaler.load_state_dict(state["sapg_actor_scaler"])
        restore_rng_state(local_rng, cuda_device=self.device)
        self._checkpoint_rank_rng = None
        self._checkpoint_rng_update = None

    @classmethod
    def load_policy(
        cls,
        *,
        ckpt_path: str,
        cfg: dict | TrainingRunConfig,
        num_envs: int,
        device: str,
    ) -> ComposedPolicy:
        checkpoint = resolve_checkpoint(ckpt_path)
        policy_cfg = copy.deepcopy(
            cfg.policy if isinstance(cfg, TrainingRunConfig) else cfg["policy"]
        )
        policy = SapgPlaybackPolicy(policy_cfg, num_envs=num_envs).to(device)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        algo_cfg = cfg.algo_cfg if isinstance(cfg, TrainingRunConfig) else cfg["algo_cfg"]
        restore_normalizers(
            policy, state["policy"], device, normalization=parse_normalization_cfg(algo_cfg)
        )
        policy.load_state_dict(state["policy"], strict=True)
        return policy.eval().requires_grad_(False)


def assemble_sapg(
    *,
    exp: TrainingRunConfig,
    dist_ctx: DistributedContext | None,
    buffer: Buffer | None = None,
) -> SAPG:
    """Build SAPG with its exploit-coefficient playback policy."""
    device = dist_ctx.device if dist_ctx is not None else exp.device
    policy = build_sapg_policy(exp.policy, num_envs=exp.num_envs).to(device)
    critic = build_critic(
        exp.critic, exp.env_info.critic_obs_dim, num_envs=exp.num_envs, device=device
    )
    algo = SAPG.setup(exp=exp, policy=policy, critic=critic, buffer=buffer, dist_ctx=dist_ctx)
    algo.rollout_policy.raw_obs_clip = exp.clip_observations
    return algo
