"""
Local single-process collector.

Orchestrates the rollout loop: steps the env, queries the rollout policy
for actions, and writes experience to the buffer.  Runs in the same
process as the learner (contrast with dex_scale's distributed collector).
"""
import copy
import os
import time
from collections import deque
from functools import partial
from typing import Dict, Iterator, Optional

import torch
from torch import Tensor

from dex_rl.collectors.action_chunks import ActionChunkExecutor, ControlStep
from dex_rl.core.buffer import Buffer, RolloutHandle
from dex_rl.core.collector import Collector as CollectorABC
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import CRITIC_OBS_KEY, RolloutRecord, is_rnn_state_key
from dex_rl.core.vec_env import VecEnv
from dex_rl.utils.action_chunks import resolve_decision_horizon
from dex_rl.utils.control_metrics import reduce_control_metric
from dex_rl.utils.metrics import info_metric_name

# DEX_RL_DEBUG_FINITE=1: assert every collected tensor is finite, naming the
# first poisoned one (obs key / action / log_prob / value / reward) and step.
_DEBUG_FINITE = bool(int(os.environ.get("DEX_RL_DEBUG_FINITE", "0")))


def _assert_finite(step_idx: int, **tensors) -> None:
    """Raise on the first non-finite tensor in ``tensors``, naming it, the collect step and
    a sample of offending env indices. Debug-only (``DEX_RL_DEBUG_FINITE=1``); booleans
    and non-tensors are skipped.
    """
    for name, t in tensors.items():
        if t is None or not isinstance(t, torch.Tensor) or t.dtype == torch.bool:
            continue
        bad = ~torch.isfinite(t)
        if bad.any():
            envs = (bad.reshape(t.shape[0], -1).any(dim=-1).nonzero().flatten()[:8].tolist()
                    if t.dim() >= 1 else [])
            raise RuntimeError(
                f"[DEBUG_FINITE] first non-finite tensor: '{name}' at collect step "
                f"{step_idx} ({int(bad.sum())}/{t.numel()} bad, env idx sample {envs})")

class LocalCollector(CollectorABC):
    """Single-process collector for vectorized environments.

    Writes rollout data directly to the buffer. Algorithm-agnostic.

    Obs splitting is driven by ``policy.obs_keys`` and
    ``policy.critic_obs_keys``.  When set, the raw env dict is split
    by concatenating the listed keys.  When ``None``, falls back to
    the standard ``{"policy": ..., "critic": ...}`` Isaac Lab convention.

    Args:
        env:             Vectorized env (gymnasium step/reset API).
        policy:          Rollout policy with ``act(obs) → RolloutRecord``.
        buffer:          Buffer with ``add_timestep()`` write interface.
        rollout_horizon: Steps collected per yield.
        num_envs:        Number of parallel environments.
        clip_actions:    Optional symmetric action clipping value.
        reward_normalizer: Optional reward transform; stats updated per step.
        collect_completed_episode_extras: Collect terminal info lists for an
            explicit consumer. The synchronous loop enables this for controllers.
        discount: Algorithm discount used to aggregate rewards within a chunk.
    """

    def __init__(
        self,
        env: VecEnv,
        policy: RolloutPolicy,
        buffer: Buffer,
        rollout_horizon: int,
        num_envs: int = 1,
        clip_actions: Optional[float] = None,
        reward_normalizer=None,
        seq_length: int = 1,
        snapshot_stride: Optional[int] = None,
        discount: Optional[float] = None,
        staleness: int = 0,
        metric_env_mask: Optional[Tensor] = None,
        collect_completed_episode_extras: bool = False,
    ) -> None:
        """Bind the env, rollout policy and buffer, and set up the per-rollout bookkeeping.

        ``snapshot_stride`` defaults to ``seq_length`` (tiling BPTT windows). ``staleness > 0``
        deep-copies the policy into a lagged behaviour copy fed from an ``(S+1)``-deep weight
        history; a negative value raises. The buffer's declared keys are captured once here
        because every write is filtered against them.
        """
        self.env = env
        self.policy = policy
        self.buffer = buffer
        self.rollout_horizon = rollout_horizon
        self.num_envs = num_envs
        self.clip_actions = clip_actions
        self.reward_normalizer = reward_normalizer
        self.collect_completed_episode_extras = collect_completed_episode_extras
        self.action_chunk_size = policy.action_chunk_size
        self.decision_horizon = resolve_decision_horizon(rollout_horizon, self.action_chunk_size)
        if self.action_chunk_size > 1 and discount is None:
            raise ValueError(
                "Chunked collection requires the algorithm discount so control-step "
                "rewards can be aggregated correctly."
            )
        self.seq_length = seq_length
        if metric_env_mask is not None and (
                metric_env_mask.shape != (num_envs,) or metric_env_mask.dtype != torch.bool):
            raise ValueError("metric_env_mask must be a boolean vector with one entry per environment")
        self._metric_env_mask = metric_env_mask
        # Snapshots are written at window STARTS, which advance by the stride.
        # It equals `seq_length` unless windows overlap, and every on-policy
        # caller leaves it unset — their windows tile.
        self._snapshot_stride = (seq_length if snapshot_stride is None
                                 else snapshot_stride)

        # Async staleness simulation (standalone prototyping): act with a policy
        # lagged ``staleness`` updates behind the learner so the stored behavior
        # log-prob (mu) is genuinely off-policy. ``_act_policy`` is the LIVE
        # policy at 0 (today's exact behavior) or an independent lagged copy
        # refreshed once per horizon from an (S+1)-deep weight history. Only the
        # net weights lag; the copy carries its own RNN state / normalizers so
        # each behavior sample is self-consistent under the weights that drew it.
        if staleness < 0:
            raise ValueError(f"staleness must be >= 0, got {staleness}")
        self.staleness = staleness
        if staleness > 0:
            self._act_policy = copy.deepcopy(policy)
            self._weight_history: Optional[deque] = deque(maxlen=staleness + 1)
        else:
            self._act_policy = policy
            self._weight_history = None
        # Pre-declared buffer keys + policy obs keys. Obs tensors are lazily
        # created in the buffer on first write, but the filter here must know
        # about them upfront to pass them through.
        self._declared_keys: set = set(buffer.declared_keys)
        self._rollout_index: int = 0
        self._producers_checked: bool = False
        self._pending_rollouts: list[tuple[RolloutHandle, int]] = []
        self._obs: Optional[Dict[str, Tensor]] = None
        self._critic_obs: Optional[Tensor] = None
        self._last_info: Optional[dict] = None
        self._ep_return: Optional[Tensor] = None
        self._ep_steps: Optional[Tensor] = None
        self._ep_cumulative: dict[str, Tensor] = {}
        self._done: Optional[Tensor] = None
        self._chunk_executor = ActionChunkExecutor(
            env,
            self._act_policy,
            self._split_obs,
            discount=discount,
            clip_actions=clip_actions,
        )

        # Public stats
        self.rollout_time: float = 0.0
        self.rollout_fps: float = 0.0
        self.mean_episode_reward: float = float("nan")
        self.mean_episode_length: float = float("nan")
        self.mean_episode_extras: dict = {}
        self.completed_episode_extras: dict[str, list[float]] = {}
        self.completed_episode_count: int = 0
        self.episode_count: int = 0

    def __iter__(self) -> Iterator[None]:
        if self._obs is None:
            self._reset_environment(reset_policy=False)

        while True:
            t0 = time.perf_counter()
            if self.staleness > 0:
                self._refresh_lagged_policy()
            # These are explicitly rollout-local. Clear the public snapshots
            # before collecting so an interrupted rollout cannot expose the
            # previous horizon's terminal values as fresh data.
            self.completed_episode_extras = {}
            self.completed_episode_count = 0
            ep_returns: list = []
            ep_lengths: list = []
            step_extras: dict[str, tuple[Tensor | int | float, Tensor | int]] = {}
            completed_extras: dict[str, list[float]] = {}
            observe = partial(
                self._observe_control_step,
                ep_returns=ep_returns,
                ep_lengths=ep_lengths,
                step_extras=step_extras,
                completed_extras=completed_extras,
            )

            # The lagged copy acts with weights `staleness` refreshes old.
            handle = self.buffer.begin_rollout(
                policy_version=max(self._rollout_index - self.staleness, 0))
            last_done = None  # captures final step's done mask for buffer.set_batch_tensor("last_done", ...)
            if _DEBUG_FINITE:
                self._debug_control_step = 0
            for step_idx in range(self.decision_horizon):
                # Hand the previous step's info to the policy so subclasses
                # (e.g. DAggerRolloutPolicy) can cache augmentation inputs.
                # Clear afterwards — info dicts hold large mask tensors and
                # we don't want them surviving the GC for the rest of the
                # step.
                self._act_policy.observe_step(self._last_info)
                self._last_info = None

                # --- Policy inference → RolloutRecord ---
                # Snapshot recurrent state at BPTT window boundaries before
                # act() — matches rl_games' ``mb_rnn_states[window_idx] = s``.
                # ``record.extras["_rnn_*"]`` references the pre-allocated
                # snapshot buffer until the next snapshot overwrites it.
                is_window_boundary = (self._snapshot_stride <= 1
                                      or step_idx % self._snapshot_stride == 0)
                if is_window_boundary:
                    self._act_policy.snapshot_rnn_state()
                # ``critic_obs`` is the privileged-state slice the env
                # wrapper extracted alongside the policy obs. We pass it
                # explicitly so RolloutPolicy.act can run the critic
                # internally and emit ``critic_obs`` into record.extras —
                # no separate value override or extras write needed below.
                record = self._act_policy.act(self._obs,
                                         critic_obs=self._critic_obs)
                if _DEBUG_FINITE:
                    _assert_finite(step_idx, **{f"obs[{k}]": v for k, v in self._obs.items()},
                                   critic_obs=self._critic_obs,
                                   action=record.action, log_prob=record.log_prob,
                                   value=record.value)
                action = record.action
                if action.shape[0] != self.num_envs:
                    raise RuntimeError(
                        "Policy action must have N environments on its leading axis, got "
                        f"{tuple(action.shape)} for N={self.num_envs}."
                    )
                obs_tensors = {
                    k: v for k, v in self._act_policy.last_obs.items() if k in self._declared_keys
                }
                if CRITIC_OBS_KEY in record.extras and CRITIC_OBS_KEY in self._declared_keys:
                    obs_tensors[CRITIC_OBS_KEY] = record.extras[CRITIC_OBS_KEY]
                self.buffer.pre_step(handle, observations=obs_tensors, dones=self._done)
                if self.buffer.window_mode == "trailing":
                    self._write_trailing_rows(dict(obs_tensors, done=self._done), complete=False)
                result = self._chunk_executor.execute(record, observe)
                chunk_reward = result.reward
                chunk_terminated = result.terminated
                chunk_truncated = result.truncated
                chunk_done = result.done
                info = result.info
                self._obs = result.obs
                self._critic_obs = result.critic_obs
                self._last_info = info

                # --- Write to buffer ---
                # RNN states go to their own coarser storage at window
                # boundaries. The buffer decides where: this counter restarts
                # every rollout, which is right for a rollout buffer and wrong
                # for a replay ring that never restarts.
                if is_window_boundary:
                    for k, v in record.extras.items():
                        if is_rnn_state_key(k) and k in self._declared_keys:
                            self.buffer.add_state_snapshot(handle, k, v)

                # CleanRL: write prev done with (obs[t], reward[t]).
                # ``terminated`` / ``truncated`` describe the transition *out of*
                # obs[t]; off-policy targets need them apart, since one ends the
                # value and the other only ends the trajectory.
                self._write_step(
                    handle,
                    record,
                    chunk_reward,
                    chunk_terminated,
                    chunk_truncated,
                    observations=obs_tensors,
                    info=info,
                    aux_targets=result.aux_targets,
                    save_rnn=False,
                )
                last_done = chunk_done
                self._done = last_done

                # --- Reset per-env policy state for finished environments ---
                if chunk_done.any():
                    self._act_policy.reset(chunk_done)

            batch_decls = self.buffer.declared_batch_keys
            if self.action_chunk_size > 1:
                # Boundary fields can outlive this rollout in a retained/queued round;
                # the executor reuses its result mask on the next decision.
                last_done = last_done.clone()
            assert self._obs is not None, "Rollout completed without current observations"
            # The boundary frame goes through the SAME pipeline as every row (image augmentation,
            # injected codes): observe the final step's info (its masks) and transform once; the
            # stored terminal_<key> and the bootstrap value below both use this frame.
            # ``_last_info`` is kept for the next rollout's first act on the same observation.
            self._act_policy.observe_step(self._last_info)
            boundary_obs = self._act_policy.transform_obs(self._obs)
            for key in boundary_obs:
                # ``terminal_<key>`` is the boundary obs[T] (dex_scale's data
                # plane ships the same name); ``last_<key>`` is the async-PPO
                # alias. Both are written only when declared.
                for boundary_key in (f"last_{key}", f"terminal_{key}"):
                    if boundary_key not in batch_decls:
                        continue
                    # Env-major ``(N, *shape)``; the buffer conforms a boundary field to its
                    # declared spec (``SlotBuffer.set_batch_tensor``), one env included.
                    self.buffer.set_batch_tensor(handle, boundary_key, boundary_obs[key])
            if self._critic_obs is not None and "terminal_critic_obs" in batch_decls:
                self.buffer.set_batch_tensor(handle, "terminal_critic_obs", self._critic_obs)

            if "last_done" in batch_decls:
                # The buffer applies the write contract (a bool flag may land in a
                # float-declared field; nothing else is cast).
                self.buffer.set_batch_tensor(handle, "last_done", last_done)

            # Bootstrap value for GAE: value of the horizon-end obs[T],
            # computed here with the live LSTM state. Recomputing on the
            # learner would use a stale critic recurrent state.
            # Only for algorithms that declared the slot — a replay learner
            # bootstraps from stored transitions and has no value head to ask.
            if "terminal_value" in batch_decls:
                terminal_value = self._act_policy.estimate_value(boundary_obs, self._critic_obs)
                self.buffer.set_batch_tensor(handle, "terminal_value", terminal_value)
                self.buffer.set_batch_tensor(handle, "terminal_done", last_done)
            # The env wrapper's once-per-rollout contract check (``TrainingEnv.check_final_obs_reported``
            # under ``truncation_bootstrap: terminal_obs``); a bare env has none.
            check = getattr(self.env, "check_final_obs_reported", None)
            if callable(check):
                check()
            self.buffer.end_rollout(handle)
            if self.buffer.window_mode == "trailing":
                self._pending_rollouts.append((handle, 0))

            # --- Stats ---
            elapsed = time.perf_counter() - t0
            self.rollout_time = elapsed
            self.rollout_fps = (self.rollout_horizon * self.num_envs) / max(elapsed, 1e-9)
            if ep_returns:
                self.mean_episode_reward = sum(ep_returns) / len(ep_returns)
                self.mean_episode_length = sum(ep_lengths) / len(ep_lengths)
                self.episode_count += len(ep_returns)
            self.mean_episode_extras = {}
            for key, (total, contributions) in step_extras.items():
                count = float(contributions)
                if self.action_chunk_size > 1 and not key.startswith("episode_cumulative/"):
                    self.mean_episode_extras[f"{info_metric_name(key)}/contributed_controls"] = (
                        count
                    )
                if count > 0:
                    self.mean_episode_extras[key] = float(total) / count
            self._rollout_index += 1
            self.completed_episode_extras = completed_extras
            self.completed_episode_count = len(ep_returns)
            yield


    def _accumulate_completed_episode_extras(
        self,
        info: dict,
        done: Tensor,
        destination: dict[str, list[float]],
    ) -> None:
        """Append terminal per-environment scalar info values for this rollout.

        A scalar reduced across the entire vector environment cannot be mapped
        back to the environments that finished, so it is intentionally ignored.
        Callers that need episode provenance (for example PBT's
        ``true_objective`` window) must expose an ``(num_envs,)`` tensor.
        ``(num_envs, 1)`` is also accepted as a scalar-per-environment shape.
        """
        done = done.reshape(-1).bool()
        if done.numel() != self.num_envs:
            raise ValueError(
                "episode done mask must contain exactly one value per "
                f"environment; got shape {tuple(done.shape)} for "
                f"num_envs={self.num_envs}."
            )
        for key, value in info.items():
            if not isinstance(value, Tensor):
                continue
            if value.dim() == 0 or value.shape[0] != self.num_envs:
                continue
            if value.numel() != self.num_envs:
                continue
            terminal_values = (
                value.detach()[done.to(device=value.device)].float().reshape(-1).tolist()
            )
            if terminal_values:
                destination.setdefault(key, []).extend(terminal_values)

    def _reset_environment(self, *, reset_policy: bool) -> None:
        """Reset all environments and rollout state at a phase boundary."""
        self._discard_pending_rollouts()
        raw_obs, info = self.env.reset()
        self._obs, self._critic_obs = self._split_obs(raw_obs)
        device = next(iter(self._obs.values())).device
        self._done = torch.ones(self.num_envs, device=device, dtype=torch.bool)
        if reset_policy:
            self._act_policy.reset(self._done)
        self._last_info = info
        self._ep_return = None
        self._ep_steps = None
        self._ep_cumulative.clear()
        self.mean_episode_reward = float("nan")
        self.mean_episode_length = float("nan")
        self.mean_episode_extras = {}
        self.completed_episode_extras = {}
        self.completed_episode_count = 0

    def _observe_control_step(
        self,
        step: ControlStep,
        *,
        ep_returns: list[float],
        ep_lengths: list[float],
        step_extras: dict[str, tuple[Tensor | int | float, Tensor | int]],
        completed_extras: dict[str, list[float]],
    ) -> None:
        reward = step.reward
        if _DEBUG_FINITE:
            _assert_finite(self._debug_control_step, reward=reward)
            self._debug_control_step += 1
        valid = step.valid
        if self.reward_normalizer is not None:
            self.reward_normalizer.update_stats(reward, step.done, valid=valid)
        if self._ep_return is None:
            self._ep_return = torch.zeros_like(reward)
            self._ep_steps = torch.zeros_like(reward)
        if valid is None:
            self._ep_return += reward
            self._ep_steps += 1
            valid_count = self.num_envs
        else:
            self._ep_return += torch.where(valid, reward, 0.0)
            self._ep_steps += valid
            valid_count = valid.sum()
        for name, increment in step.info.get("episode_cumulative", {}).items():
            if increment.shape != (self.num_envs,):
                raise ValueError(f"episode_cumulative/{name} must contain one increment per environment")
            if name not in self._ep_cumulative:
                self._ep_cumulative[name] = torch.zeros_like(increment, dtype=torch.float32)
            self._ep_cumulative[name].add_(
                increment if valid is None else torch.where(valid, increment, 0.0)
            )
        if step.done.any():
            metric_done = step.done if self._metric_env_mask is None else step.done & self._metric_env_mask
            ep_returns.extend(self._ep_return[metric_done].tolist())
            ep_lengths.extend(self._ep_steps[metric_done].tolist())
            if self.collect_completed_episode_extras:
                self._accumulate_completed_episode_extras(step.info, metric_done, completed_extras)
            self._ep_return[step.done] = 0.0
            self._ep_steps[step.done] = 0.0
            # Finalize tracked keys even when the terminal step omits them.
            # These contributions count episodes, unlike ordinary control metrics.
            for name, accumulated in self._ep_cumulative.items():
                key = f"episode_cumulative/{name}"
                total, count = step_extras.get(key, (0.0, 0))
                step_extras[key] = (
                    total + torch.where(metric_done, accumulated, 0.0).sum(),
                    count + metric_done.sum(),
                )
                accumulated[step.done] = 0.0
        if self._metric_env_mask is not None:
            valid = self._metric_env_mask if valid is None else valid & self._metric_env_mask
            valid_count = valid.sum()
        for key, value in step.info.items():
            entry = reduce_control_metric(
                value,
                num_envs=self.num_envs,
                valid=valid,
                valid_count=valid_count,
                dtype=torch.float32,
            )
            if entry is None:
                continue
            previous = step_extras.get(key)
            if previous is None:
                total, count = entry
                # Own the first scalar; later controls accumulate immediately
                # before the environment can overwrite its reporting buffers.
                if isinstance(total, Tensor):
                    total = total.to(dtype=torch.float64, copy=True)
            else:
                total, count = previous
                total += entry[0]
                count += entry[1]
            step_extras[key] = (total, count)

    def reset(self) -> None:
        """Reset environment and rollout-local state after external evaluation."""
        self._reset_environment(reset_policy=True)
        if self.reward_normalizer is not None:
            self.reward_normalizer.reset_accumulator()

    # ------------------------------------------------------------------
    # Staleness simulation
    # ------------------------------------------------------------------

    def _refresh_lagged_policy(self) -> None:
        """Push the live policy's current weights and load the S-old snapshot
        into the behavior policy.

        During warm-up (fewer than ``staleness`` horizons seen) the oldest
        available snapshot is used, so the effective lag ramps 0 → S. State
        dicts are deep-copied so a snapshot is frozen against later learner
        updates that mutate the live parameters in place.
        """
        live = {name: copy.deepcopy(mod.state_dict())
                for name, mod in self.policy.networks().items()}
        self._weight_history.append(live)
        lagged = self._weight_history[0]
        behavior_nets = self._act_policy.networks()
        for name, state in lagged.items():
            behavior_nets[name].load_state_dict(state)

    # ------------------------------------------------------------------
    # Obs splitting
    # ------------------------------------------------------------------

    def _split_obs(self, raw: dict) -> tuple:
        """Split into (policy_obs, critic_obs).

        Reuses the critic obs the env already split (the ``critic_obs`` env-wrapper
        protocol attribute, produced by :meth:`ObsConfig.extract`) when present;
        otherwise concatenates it from ``critic.obs_keys``.
        """
        policy_obs = {k: v.float() if isinstance(v, Tensor) else v
                      for k, v in raw.items()}
        # Duck-typed env-protocol attr (a compatibility boundary): env wrappers
        # that pre-split obs expose the critic tensor here.
        critic_obs = getattr(self.env, CRITIC_OBS_KEY, None)
        # Driven by the declared critic keys, not by which critic consumes
        # them: an asymmetric Q-critic has no critic but still reads them.
        if critic_obs is None:
            keys = self._act_policy.critic_obs_keys
            if keys:
                missing = [k for k in keys if k not in raw]
                if missing:
                    raise KeyError(
                        f"LocalCollector: critic_obs_keys "
                        f"references keys not in env obs: {missing}. "
                        f"Available keys: {sorted(raw)}.")
                parts = [raw[k].float() for k in keys]
                critic_obs = (torch.cat(parts, dim=-1)
                              if len(parts) > 1 else parts[0])
        return policy_obs, critic_obs

    # ------------------------------------------------------------------
    # Buffer writes
    # ------------------------------------------------------------------

    def _check_producers(self, written: set) -> None:
        """A declared per-step key nobody writes stays zero forever — a silent
        corruption class. Checked once, at the first step, before training."""
        written = written | {"reward", "done"}
        missing = sorted(k for k in self._declared_keys
                         if k not in written and not is_rnn_state_key(k))
        if missing:
            raise ValueError(
                f"algo_tensor_specs declares {missing} but this rollout produces "
                f"no such field(s); the buffer would train on zeros. Declared: "
                f"{sorted(self._declared_keys)}, produced: {sorted(written)}.")
        self._producers_checked = True

    def _write_step(
        self,
        handle: RolloutHandle,
        record: RolloutRecord,
        reward: Tensor,
        terminated: Optional[Tensor],
        truncated: Tensor,
        *,
        observations: dict[str, Tensor],
        aux_targets: Optional[Dict[str, Tensor]] = None,
        info: Optional[dict] = None,
        save_rnn: bool = False,
    ) -> None:
        """Finish the row whose observations and prior done were stored before execution.

        ``record.value`` and ``record.extras["critic_obs"]`` are already
        correct for critic algos: :meth:`RolloutPolicy.act`
        ran the critic when ``critic_obs`` was passed in. No value
        override or extras-write happens here — keeps the collector
        algo-agnostic.

        Every field is filtered against the buffer's declared keys, the same
        contract already applied to observations and ``aux_*`` targets: the
        algorithm's ``algo_tensor_specs`` decides what is stored, and the
        collector writes exactly that. It is what lets one collector serve a
        PPO policy (value, log_prob, distribution params) and an off-policy
        actor (neither) without knowing which it holds.
        """
        # Per-step tensors carrying the env batch dim explicitly.
        core: Dict[str, Tensor] = {
            "action":   record.action,
            "log_prob": record.log_prob,
            "value":    record.value,
        }
        core = {k: v for k, v in core.items()
                if v is not None and k in self._declared_keys}

        extras: Dict[str, Tensor] = {}
        for name, flag in (("terminated", terminated), ("truncated", truncated)):
            if flag is not None and name in self._declared_keys:
                extras[name] = flag
        # Distribution params (loc/scale, logits, etc.) and any other extras
        # the rollout / action head emitted come through here generically.
        # The critic value was computed by act; its consumed observation was
        # already stored before stepping, so exclude it from this post-step write.
        emitted = (record.extras if save_rnn else
                   {k: v for k, v in record.extras.items()
                    if not is_rnn_state_key(k)})
        extras.update(
            {k: v for k, v in emitted.items() if k in self._declared_keys and k != CRITIC_OBS_KEY}
        )
        if aux_targets is not None:
            extras.update({k: v for k, v in aux_targets.items() if k in self._declared_keys})
        if info is not None:
            # Preserve arbitrary declared environment labels. Staged future
            # targets own their timing and take precedence over the final info.
            for key, value in info.get("aux_info", {}).items():
                name = f"aux_{key}"
                if name in self._declared_keys and name not in extras and isinstance(value, Tensor):
                    extras[name] = value.detach()
            # Declared per-step fields the env emits under ``info["fields"]`` -- the
            # ``final_<key>`` of ``TrainingEnv(final_keys=...)`` -- forwarded by declared name,
            # the way ``aux_<k>`` comes from ``info["aux_info"]``. Only that namespace is read:
            # a top-level info tensor named like a ring column (``obs``, ``reward``) is env
            # telemetry, never a write.
            fields = dict(info.get("fields") or {})
            for name, value in fields.items():
                if name in self._declared_keys and isinstance(value, Tensor):
                    extras[name] = value

        if not self._producers_checked:
            self._check_producers(set(observations) | set(core) | set(extras))
        # Env-major ``(N, *shape)`` at any N: the buffer stores per-step fields as
        # ``[T, S, *shape]`` and reshapes every write to its row, a single env included.
        self.buffer.post_step(handle, reward=reward, **core, **extras)
        if self.buffer.window_mode == "trailing":
            self._write_trailing_rows(
                dict(reward=reward, **core, **extras),
                prewritten=set(observations) | {"done", CRITIC_OBS_KEY},
            )

    def _write_trailing_rows(
        self,
        values: dict[str, Tensor],
        *,
        complete: bool = True,
        prewritten: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        """Feed this step's fields into every published-but-incomplete round as trailing context.

        In ``trailing`` window mode a round completes only ``max(trailing_steps)`` steps after
        ``end_rollout``: each pending handle receives the fields whose declared
        ``trailing_steps`` still cover its offset, at row ``decision_horizon + offset``
        (buffer rows count decisions), is
        completed once its context is full, and then leaves the pending list.

        ``complete=False`` persists borrowed observations and prior done before
        execution, without advancing any pending row. The completing call writes
        transition results, excludes those ``prewritten`` inputs, and advances
        each pending row once. Both phases share the same trailing-window walk.
        """
        steps = self.buffer.trailing_steps
        length = max(steps.values())
        for index, (handle, offset) in enumerate(self._pending_rollouts):
            if complete:
                fields = {
                    key: values[key]
                    for key, count in steps.items()
                    if offset < count and key not in prewritten
                }
            else:
                fields = {
                    key: values[key]
                    for key, count in steps.items()
                    if offset < count and key in values
                }
            self.buffer.write_timestep(handle, self.decision_horizon + offset, **fields)
            if not complete:
                continue
            if offset + 1 == length:
                self.buffer.complete_rollout(handle)
            self._pending_rollouts[index] = (handle, offset + 1)
        self._pending_rollouts = [(handle, offset) for handle, offset in self._pending_rollouts if offset < length]

    def _discard_pending_rollouts(self) -> None:
        """Abandon every round still waiting for trailing context; called at a reset, which breaks
        the continuity those rows would have needed.
        """
        for handle, _ in self._pending_rollouts:
            self.buffer.abandon_rollout(handle)
        self._pending_rollouts.clear()
