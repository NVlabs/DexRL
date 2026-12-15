"""Off-policy assemblers — build components from ``exp`` and wire them.

Registered into :mod:`dex_rl.algos.registry` by the package ``__init__``, under
both ``sac`` and ``td3``: one class, two names, and the YAML still states which
losses it wants.
"""
from __future__ import annotations

from typing import Any, Optional

from dex_rl.algos.off_policy.algo import (
    TERMINAL_OBS_NEEDS_LOCAL_COLLECTOR,
    WARMUP_ACTIONS,
    OffPolicy,
    reject_uniform_warmup_for_external_collection,
)
from dex_rl.algos.off_policy.config import OffPolicyConfig
from dex_rl.buffers import ReplayRules, SlotBuffer
from dex_rl.core.buffer import Buffer
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.models.factory import attach_inference_normalizers, build_policy
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.normalization import require_choice


def _check_algorithm_matches_loss(exp: Any) -> None:
    """``--algorithm sac`` and ``policy_loss: td3`` is a config mix-up, not a
    variant: the run would log under one name and train the other."""
    declared = str((exp.algo_cfg or {}).get("policy_loss", "")).lower()
    if declared and exp.algorithm in ("sac", "td3") and declared != exp.algorithm:
        raise ValueError(
            f"--algorithm {exp.algorithm!r} does not match "
            f"algo_cfg.policy_loss={declared!r}. Run the algorithm whose config "
            f"you loaded, or fix policy_loss.")


def _check_rollout_tiles_windows(exp: Any) -> None:
    """A recurrent run needs whole windows per rollout.

    The collector snapshots recurrent state on its own step counter, which
    restarts every rollout, while the replay ring's windows do not. They only
    agree when the horizon is a whole number of windows — otherwise snapshots
    drift into the middle of a window, where they mean nothing.
    """
    recurrent = (exp.algo_cfg or {}).get("recurrent") or {}
    seq_length = recurrent.get("seq_length")
    if not seq_length:
        return
    # Snapshots land on window STARTS, which advance by the stride — so it is the
    # stride the horizon has to tile, not the window width. They are equal unless
    # windows overlap.
    stride = recurrent.get("stride", seq_length)
    if exp.rollout_horizon % stride == 0:
        return
    raise ValueError(
        f"rollout_horizon={exp.rollout_horizon} must be a multiple of "
        f"algo_cfg.recurrent.stride={stride}: the collector marks window "
        f"boundaries relative to the rollout, so a partial window would store "
        f"recurrent state that does not belong to the window it indexes.")


def assemble_off_policy_algorithm(
    *,
    exp: Any,
    dist_ctx: Optional[DistributedContext],
    buffer: Buffer | None = None,
    **_: Any,
) -> OffPolicy:
    """Build OffPolicy; an omitted buffer can be allocated from ``tensor_specs`` later."""
    _check_algorithm_matches_loss(exp)
    _check_rollout_tiles_windows(exp)
    device = dist_ctx.device if dist_ctx is not None else exp.device
    policy = build_policy(exp.policy, num_envs=exp.num_envs, device=device)
    return OffPolicy.setup(exp=exp, policy=policy, buffer=buffer, dist_ctx=dist_ctx)


def assemble_off_policy_rollout_policy(
    *,
    exp: Any,
    env: Any = None,
    dist_ctx: Optional[DistributedContext] = None,
    **_: Any,
) -> RolloutPolicy:
    """Build the inference-side actor (no critics, no optimizer, no buffer)."""
    _check_rollout_tiles_windows(exp)
    algo_cfg = exp.algo_cfg or {}
    recurrent = algo_cfg.get("recurrent") or {}
    if str(recurrent.get("critic_state_init", "zero")).lower() == "stored":
        raise NotImplementedError(
            "algo_cfg.recurrent.critic_state_init='stored' advances the Q "
            "critics' recurrent state during rollout, which needs their weights "
            "on the rollout host. The distributed rollout worker shares only the "
            "actor (Algorithm.networks_for_sharing returns just 'model'), so a "
            "worker-built rollout policy cannot advance them. Use "
            "critic_state_init='zero' for distributed rollouts, or run "
            "single-process where the learner's own rollout policy holds the "
            "live critics.")
    algo_cfg.setdefault("warmup_actions", OffPolicyConfig.warmup_actions)
    # The learner refuses the same pairing in ``OffPolicy.validate_external_collection``,
    # before any worker boots a simulator; this is the worker-side twin of that check.
    reject_uniform_warmup_for_external_collection(
        require_choice(algo_cfg, "warmup_actions", WARMUP_ACTIONS, where="algo_cfg"))

    bootstrap = (exp.algo_cfg or {}).get("truncation_bootstrap", OffPolicyConfig.truncation_bootstrap)
    if str(bootstrap).lower() == "terminal_obs":
        # The learner refuses the same in OffPolicy.validate_external_collection; this is the
        # worker-side twin for a rollout policy built without a learner in the process.
        raise NotImplementedError(TERMINAL_OBS_NEEDS_LOCAL_COLLECTOR)
    device = dist_ctx.device if dist_ctx is not None else exp.device
    policy = build_policy(exp.policy, num_envs=exp.num_envs, device=device)
    policy.eval()
    if policy.action_head.action_chunk_size != 1:
        raise ValueError(
            "Multi-action rollouts support PPO and synchronous DAgger only; SAC/TD3 require action_chunk_size=1."
        )
    policy.requires_grad_(False)
    # Matching normalizer placeholders so learner-trained statistics have an IPC
    # destination; without them the rollout would act on unnormalized obs.
    attach_inference_normalizers(policy, exp.algo_cfg, device)

    critic_obs_keys = [
        key for key in (exp.q_critic or {}).get("obs_specs", {})
        if key not in exp.policy.get("obs_specs", {})
    ]
    rollout_policy = RolloutPolicy(policy=policy, critic_obs_keys=critic_obs_keys or None)
    rollout_policy.decision_horizon = exp.rollout_horizon
    if recurrent:
        rollout_policy.decision_seq_length = recurrent["seq_length"]
        rollout_policy.decision_snapshot_stride = recurrent.get("stride", recurrent["seq_length"])
    else:
        rollout_policy.decision_seq_length = 1
        rollout_policy.decision_snapshot_stride = 1
    from dex_rl.utils.reward_norm import RewardNormalizer

    tracker = RewardNormalizer.from_config(
        algo_cfg.get("normalization", {}).get("reward", {}),
        num_envs=exp.num_envs, gamma=algo_cfg.get("gamma", OffPolicyConfig.gamma), device=device,
        where="algo_cfg.normalization.reward")
    if tracker.has_running_stats:
        rollout_policy.reward_statistics = tracker
    return rollout_policy


def assemble_off_policy_buffer(
    *,
    exp: Any,
    device: str,
    decision_horizon: int | None = None,
    **_: Any,
) -> SlotBuffer:
    """Build the replay buffer: mechanism from the top-level ``buffer`` block,
    replay rules from ``algo_cfg.replay``.

    ``buffer`` carries the standalone host keys —
    ``capacity_slots`` (required; a multiple of ``num_envs``, one round = one
    horizon from every env) and ``learner_read``; ``batch_slots`` is a
    whole-horizon consumer's field and is refused here at binding.
    ``window_mode`` is read from this YAML by both hosts, after overrides.
    ``algo_cfg.replay`` — ``sampling``, ``retention``, ``flow_control``,
    ``min_complete_slots`` — is the algorithm's and reads identically under
    every host. A slot is one env's horizon, so the horizon never appears here
    and the transition count is ``capacity_slots × T``.
    """
    from dex_rl.buffers.slot_buffer import split_buffer_block
    block = dict(exp.buffer or {})
    if "capacity_slots" not in block:
        raise ValueError(
            "buffer.capacity_slots is required for off-policy training: slots retained, "
            "a multiple of num_envs (one round = one horizon from every env = num_envs slots).")
    capacity_slots, batch_slots, learner_read, window_mode = split_buffer_block(block)
    replay = OffPolicy.resolve_replay_config((exp.algo_cfg or {}).get("replay"))
    replay_rules = ReplayRules.from_config(replay)
    horizon = int(exp.rollout_horizon)
    if decision_horizon is not None and decision_horizon != horizon:
        raise ValueError(
            "SAC/TD3 require single-action decisions: decision_horizon must equal "
            f"rollout_horizon={horizon}, got {decision_horizon}."
        )
    recurrent = (exp.algo_cfg or {}).get("recurrent") or {}
    n_step = int((exp.algo_cfg or {}).get("n_step", 1))
    if window_mode == "trailing" and recurrent:
        raise ValueError("window_mode=trailing currently supports feed-forward SAC/TD3 only")
    if recurrent:
        span = int(recurrent.get("burn_in", 0)) + int(recurrent.get("seq_length", 0)) + n_step
        if span > horizon and window_mode != "logical":
            raise ValueError(
                f"algo_cfg.recurrent burn_in + seq_length + n_step = {span} exceeds "
                f"rollout_horizon={horizon}; a window never leaves its slot.")
    elif window_mode == "default" and n_step + 1 > horizon:
        raise ValueError(
            f"algo_cfg.n_step + 1 = {n_step + 1} exceeds rollout_horizon={horizon}; "
            f"a window never leaves its slot.")
    print(f"[off-policy] slot buffer: {capacity_slots:,} slots "
          f"({capacity_slots // int(exp.num_envs)} rounds of {exp.num_envs}) x T={horizon} = "
          f"{capacity_slots * horizon:,} transitions, "
          f"retention={type(replay_rules.retention).__name__}, "
          f"flow_control={type(replay_rules.flow).__name__}")
    return SlotBuffer(horizon=horizon, slots_per_round=int(exp.num_envs), device=device,
                      capacity_slots=capacity_slots, batch_slots=batch_slots,
                      min_complete_slots=replay.get("min_complete_slots"), replay_rules=replay_rules,
                      learner_read=learner_read, window_mode=window_mode)
