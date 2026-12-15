"""Shared test utilities for simulating rollouts."""
from typing import Dict

import torch
from torch import Tensor

from dex_rl.core.types import is_rnn_state_key

_OPEN: dict = {}   # buffer id -> the RolloutHandle of the round a test is writing


def read(buffer):
    """What was stored, without consuming it — a test looking, not training."""
    return dict(buffer.peek().data)


def reduce_windows(batch: Dict[str, Tensor], gamma: float) -> Dict[str, Tensor]:
    """The target's parts of a flat ``draw_nstep`` batch — what ``OffPolicy.reduce_windows``
    adds inside the critic step, here without an algorithm or a reward normalizer, so a
    buffer-level test can read ``nstep_reward`` / ``discount`` / ``bootstrap_mask`` off what
    it drew. Writes into ``batch`` and returns it."""
    from dex_rl.utils.returns import compute_n_step_rewards

    nstep_reward, discount, bootstrap_mask, _ = compute_n_step_rewards(
        batch["reward"], batch["window_steps"], batch["window_terminated"], gamma
    )
    batch.update(nstep_reward=nstep_reward, discount=discount, bootstrap_mask=bootstrap_mask)
    return batch


def critic_terms(critic, batch):
    """The critic's loss on an already prepared minibatch, outside an algorithm's StepRunner:
    the decorated ``critic_context`` math, the critic's ``losses`` registry summed over it.
    Returns ``(loss, logs, ctx)``: the weighted total, the registry's logs and the context."""
    ctx = critic.critic_context(batch)
    loss, logs = critic.losses.compute_all(apply_at="critic", **ctx)
    return loss, logs, ctx


def critic_step(critic, batch):
    """One optimizer step of a bare ``Critic`` on an already prepared minibatch, outside an
    algorithm's StepRunner: :func:`critic_terms`, then ``backward_step`` on the critic's own
    optimizer. Returns the loss (computed on the pre-step parameters)."""
    loss, _logs, _ctx = critic_terms(critic, batch)
    critic.dist.backward_step(
        loss, critic.optimizer, critic.graph.parameters(), scaler=None, max_grad_norm=1e9)
    return loss


def spy_critic_step(critic, seen, key="batch"):
    """Wrap the critic's bound optimizer step so the (prepared) minibatch it trains on lands in
    ``seen[key]`` (cloned); the algorithm looks the step up on the critic at call time."""
    real_step = critic.critic_opt_step

    def spy(batch):
        seen[key] = {k: v.detach().clone() for k, v in batch.items() if isinstance(v, torch.Tensor)}
        return real_step(batch)

    critic.critic_opt_step = spy


def rollout_step(algo, obs, reward, done, info=None, truncated=None, critic_obs=None,
                 extra_fields=None):
    """Simulate one rollout step: policy act → buffer write.

    This is the test equivalent of what the collector does in production.
    """
    if not algo.buffer.filling:
        _OPEN[id(algo.buffer)] = algo.buffer.begin_rollout(policy_version=algo._current_update_count())
    handle = _OPEN[id(algo.buffer)]
    if truncated is None and "truncated" in algo.buffer.timestep_keys:
        truncated = torch.zeros_like(done, dtype=torch.bool)
    if info is None:
        info = {}

    # Pass critic_obs through so RolloutPolicy.act runs the critic
    # internally and stashes the slice in record.extras["critic_obs"].
    # This mirrors LocalCollector — the test helper should not diverge.
    record = algo.rollout_policy.act(obs, critic_obs=critic_obs)

    # Per-key obs (matches buffer allocation)
    obs_tensors = {k: v.float() for k, v in algo.rollout_policy.last_obs.items()}

    value = record.value
    extras: Dict[str, Tensor] = {}
    if truncated is not None:
        extras["truncated"] = truncated
    # Distribution params (loc/scale, logits, …), the asymmetric
    # critic_obs (when critic is configured), and any other named
    # tensors flow through ``record.extras`` generically — the action
    # head's ``dist_param_specs`` and the algo's ``algo_tensor_specs``
    # declare the slot names.
    # Recurrent-state snapshots (present only when the caller snapshotted at a
    # window boundary) go to their own storage, as LocalCollector routes them.
    stride = max(int(algo.seq_length), 1)
    at_window_start = algo.buffer._step % stride == 0
    for k in [k for k in record.extras if is_rnn_state_key(k)]:
        v = record.extras[k]
        if at_window_start and k in algo.buffer.declared_keys:
            algo.buffer.add_state_snapshot(handle, k, v.squeeze(0) if algo.buffer.N == 1 and v.dim() > 1 else v)
    extras.update({k: v for k, v in record.extras.items() if not is_rnn_state_key(k)})
    if extra_fields:
        # Declared per-step fields the policy does not consume.
        extras.update(extra_fields)
    aux_info = info.get("aux_info", {})
    for k, v in aux_info.items():
        if isinstance(v, Tensor):
            extras[f"aux_{k}"] = v
    if "aux_valid_mask" in algo.buffer.timestep_keys:
        extras["aux_valid_mask"] = (~done.bool()).unsqueeze(-1).expand(-1, algo.action_chunk_size)
        for key in algo.rollout_policy.aux_target_shapes:
            if extras[key].ndim == 2:
                extras[key] = extras[key].unsqueeze(1)

    rn = getattr(algo, "reward_normalizer", None)
    if rn is not None:
        rn.update_stats(reward, done)
    if algo.buffer.N == 1:
        sq_obs = {k: v.squeeze(0) if v.dim() > 1 else v for k, v in obs_tensors.items()}
        algo.buffer.add_timestep(
            handle,
            **sq_obs, action=record.action.squeeze(0),
            log_prob=record.log_prob.squeeze(0), value=value.squeeze(0),
            reward=reward.squeeze() if reward.dim() > 0 else reward,
            done=done.squeeze() if done.dim() > 0 else done,
            **{k: v.squeeze(0) if v.dim() > 0 else v for k, v in extras.items()},
        )
    else:
        algo.buffer.add_timestep(
            handle,
            **obs_tensors, action=record.action,
            log_prob=record.log_prob, value=value,
            reward=reward, done=done, **extras,
        )

    return record


def end_rollout(algo, last_obs, last_critic_obs=None):
    """Simulate end-of-horizon: compute terminal value and store in buffer.

    Call this after all rollout_step() calls and before algo.update().
    """
    handle = _OPEN[id(algo.buffer)]
    if not isinstance(last_obs, dict):
        last_obs = {"obs": last_obs}
    terminal_value = algo.rollout_policy.estimate_value(last_obs, last_critic_obs)
    if algo.buffer.N == 1:
        terminal_value = terminal_value.squeeze(0)
    algo.buffer.set_batch_tensor(handle, "terminal_value", terminal_value)
    algo.buffer.set_batch_tensor(handle, "terminal_done", torch.zeros_like(terminal_value, dtype=torch.bool))
    # Declared boundary-obs slots (exploration modules) — mirrors LocalCollector.
    decls = algo.buffer.declared_batch_keys
    for key, v in last_obs.items():
        boundary_key = f"terminal_{key}"
        if boundary_key in decls:
            if algo.buffer.N == 1 and v.dim() > 1:
                v = v.squeeze(0)
            algo.buffer.set_batch_tensor(handle, boundary_key, v.float())
    if last_critic_obs is not None and "terminal_critic_obs" in decls:
        v = last_critic_obs
        if algo.buffer.N == 1 and v.dim() > 1:
            v = v.squeeze(0)
        algo.buffer.set_batch_tensor(handle, "terminal_critic_obs", v.float())
    algo.buffer.end_rollout(handle)


def fill_rounds(buffer, rounds: int, step) -> None:
    """Write ``rounds`` whole horizons of synthetic steps: ``step()`` returns
    the per-step keyword tensors. What a collector does, without one."""
    for r in range(rounds):
        handle = buffer.begin_rollout(policy_version=r)
        for _ in range(buffer.T):
            buffer.add_timestep(handle, **step())
        buffer.end_rollout(handle)


def run_critic_update(critic, *, flat_view, seq_length=1):
    """Exercise the shared production critic schedule without a rollout collector."""
    from types import MethodType, SimpleNamespace

    from dex_rl.core.algorithm import Algorithm
    from dex_rl.core.optimizer_step import bind_optimizer_steps
    from dex_rl.core.step_runner import StepRunner
    from dex_rl.utils.metrics import MetricAccumulator

    runner = StepRunner(
        compile_mode=None, cuda_graph=False, amp=critic.amp, amp_dtype=critic.amp_dtype,
        device=critic.device, dist=critic.dist, networks=lambda: {"critic": critic.net},
    )
    bind_optimizer_steps(critic, runner, registry=critic.losses, max_grad_norm=1.0)
    context = SimpleNamespace(
        critic=critic, _flat_view=flat_view, _rnn_initials=None, seq_length=seq_length,
        decision_seq_length=seq_length,
        step_runner=runner, value_normalizer=None, _fresh_rows=lambda batch: None,
        _planner_metadata=None,
    )
    context._get_planner_metadata = MethodType(Algorithm._get_planner_metadata, context)
    context._critic_stats_step = MethodType(Algorithm._critic_stats_step, context)
    context._critic_step = MethodType(Algorithm._critic_step, context)
    totals = MetricAccumulator()
    Algorithm._critic_epochs(context, totals)
    return totals.mean()["critic_loss"]
