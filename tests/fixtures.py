"""Shared test fixtures for algorithm tests."""
from typing import Optional

import torch

import dex_rl.nn  # noqa: F401  — register dex-rl blocks with neural_blocks
from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer, ReplayRules
from dex_rl.models.build import build_critic_from_config
from dex_rl.models.policies.composed import ComposedPolicy

# Off-policy fixtures: a feed-forward test collects 4-step rollouts; a recurrent one
# needs burn_in + seq_length + n_step to fit inside one slot, so 16. Collectors in the
# tests take their horizon from the buffer (``algo.buffer.T``).
FF_HORIZON = 4
RECURRENT_HORIZON = 16


def _action_head_cfg(emb_dim: int, action_dim: int, sigma_mode: str = "free",
                     fixed_sigma=None, log_std_bounds=None, squash="none",
                     action_bounds=None, tanh_loc=False, log_std_init=0.0,
                     sampling_mode="icdf") -> dict:
    """Gaussian action-head block dict. Full-cov wires ``scale_tril`` in place
    of ``scale``. ``log_std_bounds`` defaults to the preset's neutral (no-clamp)
    range; ``fixed_sigma`` is added only for ``sigma_mode="fixed"``;
    ``sampling_mode`` is always emitted (required, preset-sourced). A squashed
    head (``squash != "none"``) additionally wires the ``mode`` bus output."""
    if log_std_bounds is None:
        log_std_bounds = (float("-inf"), float("inf"))
    scale_key = "scale_tril" if sigma_mode == "predicted_full" else "scale"
    predict_outputs = {"loc": "loc", scale_key: scale_key, "action": "action",
                       "log_prob": "log_prob", "entropy": "entropy"}
    if squash != "none":
        predict_outputs["mode"] = "mode"
    cfg = {
        "type": "GaussianActionHeadBlock",
        "inputs": {"emb": "emb", "action": "action"},
        "outputs": {"loc": "loc", scale_key: scale_key,
                    "log_prob": "log_prob", "entropy": "entropy"},
        "predict_inputs": {"emb": "emb"},
        "predict_outputs": predict_outputs,
        "input_dim": emb_dim,
        "action_dim": action_dim,
        "log_std_init": log_std_init,
        "mean_activation": "none",
        "sigma_mode": sigma_mode,
        "log_std_bounds": list(log_std_bounds),
        "squash": squash,
        "sampling_mode": sampling_mode,
    }
    if fixed_sigma is not None:
        cfg["fixed_sigma"] = fixed_sigma
    if action_bounds is not None:
        cfg["action_bounds"] = action_bounds
    if tanh_loc:
        cfg["tanh_loc"] = True
    return cfg


def make_policy_cfg(obs_dim: int, action_dim: int, hidden_dims=None,
                    obs_keys=("obs",), obs_shapes=None, sigma_mode="free",
                    fixed_sigma=None, log_std_bounds=None, squash="none",
                    action_bounds=None, tanh_loc=False, log_std_init=0.0,
                    value_head=True, sampling_mode="icdf") -> dict:
    """Build a graph-shaped policy config matching the legacy
    MLPBackbone + GaussianHead + Linear(emb, 1) topology.

    ``obs_shapes`` maps obs key → per-key shape tuple.  When provided,
    obs_specs is included so the policy runs a dummy predict pass to infer
    bus_specs at construction time.  When omitted (the default), obs_specs
    is only included when there is a single obs key (where obs_dim is
    unambiguously that key's shape).
    """
    if hidden_dims is None:
        hidden_dims = [32, 32]
    emb_dim = hidden_dims[-1] if hidden_dims else obs_dim
    # Build obs_specs: only when shapes are unambiguous.
    if obs_shapes is None and len(obs_keys) == 1:
        obs_shapes = {k: (obs_dim,) for k in obs_keys}
    cfg = {
        "obs_keys": list(obs_keys),
        "graph": {
            "encoder": {
                "type": "MLPEncoderBlock",
                "interlayer_norm": False, "first_activation": None,
                "inputs": list(obs_keys),
                "outputs": {"embedding": "emb"},
                "input_dim": obs_dim,
                "hidden_dims": list(hidden_dims),
                "activation": "elu",
            },
            "action_head": _action_head_cfg(
                emb_dim, action_dim, sigma_mode, fixed_sigma, log_std_bounds,
                squash, action_bounds, tanh_loc, log_std_init, sampling_mode),
        },
    }
    if value_head:
        # Off-policy actors keep their value in separate Q critics, so they are
        # built without one.
        cfg["graph"]["value_head"] = {
            "type": "LinearValueHeadBlock",
            "inputs": {"emb": "emb"},
            "outputs": {"value": "value"},
            "input_dim": emb_dim,
        }
    if obs_shapes is not None:
        cfg["obs_specs"] = {
            k: {"shape": list(obs_shapes.get(k, (obs_dim,))), "dtype": "float32"}
            for k in obs_keys
        }
    return cfg


def make_policy(obs_dim: int, action_dim: int, hidden_dims=None,
                obs_keys=("obs",), obs_shapes=None, sigma_mode="free",
                fixed_sigma=None, log_std_bounds=None, squash="none",
                action_bounds=None, tanh_loc=False, log_std_init=0.0,
                value_head=True, num_envs=1, sampling_mode="icdf") -> ComposedPolicy:
    """Create a graph-backed ComposedPolicy for tests."""
    cfg = make_policy_cfg(obs_dim, action_dim, hidden_dims, obs_keys, obs_shapes,
                          sigma_mode=sigma_mode, fixed_sigma=fixed_sigma,
                          log_std_bounds=log_std_bounds, squash=squash,
                          action_bounds=action_bounds, tanh_loc=tanh_loc,
                          log_std_init=log_std_init, value_head=value_head,
                          sampling_mode=sampling_mode)
    return ComposedPolicy(cfg, num_envs=num_envs)


def make_policy_with_aux(obs_dim: int, action_dim: int,
                         hidden_dims=None, aux_output_dim: int = 3,
                         pred_key: str = "pred_object_pos") -> ComposedPolicy:
    """Policy with an MLPHeadBlock head appended to the graph."""
    if hidden_dims is None:
        hidden_dims = [32]
    emb_dim = hidden_dims[-1]
    cfg = make_policy_cfg(obs_dim, action_dim, hidden_dims)
    cfg["graph"]["aux_head"] = {
        "type": "MLPHeadBlock",
        "inputs": {"emb": "emb"},
        "outputs": {"prediction": pred_key},
        "input_dim": emb_dim,
        "output_dim": aux_output_dim,
        "hidden_dims": [16],
        "activation": "elu",
    }
    return ComposedPolicy(cfg, num_envs=1)


def make_lstm_policy_cfg(
    obs_dim: int,
    action_dim: int,
    *,
    lstm_units: int = 32,
    lstm_layers: int = 1,
    mlp_units=(),
    activation: str = "elu",
    layer_norm: bool = True,
    before_mlp: bool = True,
    concat_input: bool = False,
    concat_output: bool = False,
    obs_keys=("obs",),
    sigma_mode: str = "free",
    fixed_sigma=None,
    log_std_bounds=None,
) -> dict:
    """Build a graph-shaped LSTM policy config matching the legacy
    LSTMBackbone + GaussianHead + Linear(emb, 1) topology."""
    if before_mlp:
        emb_dim = (mlp_units[-1] if mlp_units else lstm_units)
        if concat_output and not mlp_units:
            emb_dim = lstm_units + obs_dim
    else:
        emb_dim = lstm_units + obs_dim if concat_output else lstm_units
    return {
        "obs_keys": list(obs_keys),
        "obs_specs": {
            k: {"shape": [obs_dim], "dtype": "float32"}
            for k in obs_keys
        },
        "graph": {
            "encoder": {
                "type": "LSTMEncoderBlock",
                "inputs": {"x": obs_keys[0], "dones": "_dones"},
                "predict_inputs": {"x": obs_keys[0]},
                "outputs": {"embedding": "emb"},
                "input_dim": obs_dim,
                "lstm_units": lstm_units,
                "lstm_layers": lstm_layers,
                "mlp_units": list(mlp_units),
                "activation": activation,
                "layer_norm": layer_norm,
                "before_mlp": before_mlp,
                "concat_input": concat_input,
                "concat_output": concat_output,
            },
            "action_head": _action_head_cfg(
                emb_dim, action_dim, sigma_mode, fixed_sigma, log_std_bounds),
            "value_head": {
                "type": "LinearValueHeadBlock",
                "inputs": {"emb": "emb"},
                "outputs": {"value": "value"},
                "input_dim": emb_dim,
            },
        },
    }


def make_lstm_policy(obs_dim: int, action_dim: int, *,
                     num_envs: int = 1, **kwargs) -> ComposedPolicy:
    """Create a graph-backed recurrent ComposedPolicy for tests."""
    cfg = make_lstm_policy_cfg(obs_dim, action_dim, **kwargs)
    return ComposedPolicy(cfg, num_envs=num_envs)


def apply_lr_cfg(cfg: dict, overrides: dict) -> int:
    """Translate legacy-style LR test kwargs into nested optimizer/lr_scheduler blocks.

    Consumes ``lr``, ``lr_schedule``, ``kl_threshold``, ``schedule_type``, ``lr_min``,
    ``lr_max``, ``num_updates`` from ``overrides`` and writes the nested blocks onto
    ``cfg``. Lets the many ``make_ppo(kl_threshold=...)`` call sites keep working.

    Returns the loop cap, which the caller passes to the algo as ``num_updates``:
    it is no longer a valid algo_cfg key.
    """
    cfg.setdefault("optimizer", {"type": "torch.optim.Adam", "lr": overrides.pop("lr", 3e-4)})
    sched = overrides.pop("lr_schedule", None)
    kl = overrides.pop("kl_threshold", None)
    schedule_type = overrides.pop("schedule_type", "legacy")
    lr_min = overrides.pop("lr_min", None)
    lr_max = overrides.pop("lr_max", None)
    num_updates = overrides.pop("num_updates", None)
    if sched in ("fixed", "none", "null", "constant"):
        return num_updates or 0
    if sched in ("linear", "cosine"):
        if sched == "linear":
            # LinearLRScheduler takes num_updates directly.
            block = {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler",
                     "num_updates": num_updates or 0}
            if lr_min is not None:
                block["lr_min"] = lr_min
        else:
            # CosineAnnealingLR's T_max is fed from the top-level num_updates.
            block = {"type": "torch.optim.lr_scheduler.CosineAnnealingLR"}
        cfg["lr_scheduler"] = block
    elif kl is not None:
        block = {"type": "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler",
                 "kl_threshold": kl, "schedule_type": schedule_type}
        if lr_min is not None:
            block["lr_min"] = lr_min
        if lr_max is not None:
            block["lr_max"] = lr_max
        cfg["lr_scheduler"] = block
    return num_updates or 0


# Legacy flat-field defaults reproduced by ``apply_norm_cfg`` when a test omits a
# value — consolidated here (not scattered) so this shim stays faithful to the
# pre-nested-config API.  Production code carries no such clip default: once a
# feature is enabled the nested config must state the value explicitly.
_LEGACY_OBS_CLIP = 5.0
_LEGACY_VALUE_CLIP = 5.0

def apply_norm_cfg(cfg: dict, overrides: dict) -> None:
    """Translate flat normalization test kwargs into a nested ``normalization`` block.

    Pops ``normalize_obs`` / ``obs_clip`` / ``normalize_value`` / ``value_clip`` /
    ``reward_scale`` / ``ignore_keys_normalize_input``, or explicit
    ``reward`` / ``value`` / ``advantage`` blocks, from ``overrides``.
    """
    obs_enabled = overrides.pop("normalize_obs", False)
    obs_clip = overrides.pop("obs_clip", _LEGACY_OBS_CLIP)
    ignore = overrides.pop("ignore_keys_normalize_input", [])
    val_enabled = overrides.pop("normalize_value", False)
    val_clip = overrides.pop("value_clip", _LEGACY_VALUE_CLIP)
    # Omitting reward config falls through to production's default (disabled,
    # which builds a scalar-identity normalizer) so tests exercise that path; an
    # explicit reward_scale still maps to an enabled scalar normalizer.
    reward_scale = overrides.pop("reward_scale", None)
    reward_default = ({"enabled": True, "mode": "scalar", "scale": reward_scale}
                      if reward_scale is not None else {"enabled": False})
    reward = overrides.pop("reward", reward_default)
    value = overrides.pop("value",
                          {"enabled": val_enabled, "mode": "running", "clip": val_clip,
                           "update_from": "values_and_returns"})
    advantage = overrides.pop("advantage", {"enabled": True, "scope": "rollout"})
    cfg["normalization"] = {
        "obs": {"enabled": obs_enabled, "clip": obs_clip, "ignore_keys": ignore},
        "reward": reward,
        "value": value,
        "advantage": advantage,
    }


def make_ppo(obs_dim: int, action_dim: int, num_envs: int = 1,
             horizon: int = 4, **cfg_overrides):
    """Create policy + buffer + PPO with sensible defaults.

    Returns (algo, policy, buffer).
    """
    hidden_dims = cfg_overrides.pop("hidden_dims", [32, 32])
    policy = make_policy(
        obs_dim, action_dim, hidden_dims=hidden_dims,
        sigma_mode=cfg_overrides.pop("sigma_mode", "free"),
        fixed_sigma=cfg_overrides.pop("fixed_sigma", None),
        log_std_bounds=cfg_overrides.pop("log_std_bounds", None),
        squash=cfg_overrides.pop("squash", "none"),
        action_bounds=cfg_overrides.pop("action_bounds", None),
        sampling_mode=cfg_overrides.pop("sampling_mode", "icdf"))
    # algo_cfg.replay is the replay rules; the same block builds the buffer's
    # ReplayRules (as assemble_buffer does) and stays in the algo cfg.
    replay = cfg_overrides.get("replay")
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu",
                        replay_rules=ReplayRules.from_config(replay) if replay else None)
    cfg = {
        "obs_shape": (obs_dim,),
        "action_shape": (action_dim,),
        "num_envs": num_envs,
        "device": "cpu",
        "minibatch_size": max(num_envs * horizon, 1),
        "num_epochs": 1,
    }
    num_updates = apply_lr_cfg(cfg, cfg_overrides)
    apply_norm_cfg(cfg, cfg_overrides)
    cfg.update(cfg_overrides)
    algo = PPO(policy, buffer, cfg, num_updates=num_updates)
    return algo, policy, buffer


def _replay_block(cfg_overrides: dict) -> dict:
    """Pop the test-side ``min_complete_slots`` (default one slot: met at the
    first round) into an ``algo_cfg.replay`` block with RecycleOldest retention.
    The block stays in ``cfg_overrides`` so the algorithm reads the same one
    the buffer was built from, as ``assemble_buffer`` arranges."""
    replay = dict(cfg_overrides.pop("replay", None) or {})
    replay.setdefault("retention", "RecycleOldest")
    slots = cfg_overrides.pop("min_complete_slots", None)
    if slots is not None:
        replay["min_complete_slots"] = int(slots)
    replay.setdefault("min_complete_slots", 1)
    cfg_overrides["replay"] = replay
    return replay


def make_off_policy_algo_cfg(obs_dim: int, action_dim: int, num_envs: int,
                             *, policy_loss: str = "sac", **overrides) -> dict:
    """Algorithm config for :class:`OffPolicy` with every required block spelled out.

    SAC and TD3 differ only in the three fields the algorithm keys off:
    the actor objective, where the target action comes from, and whether a
    temperature exists.
    """
    sac = policy_loss == "sac"
    cfg = {
        "policy_loss":  policy_loss,
        # Required for td3 and rejected for sac, so it is keyed off the objective
        # rather than always present.
        **({"actor_action": "mode"} if not sac else {}),
        "actor_q_reduction": "min" if sac else "first",
        "obs_shape":    (obs_dim,),
        "action_shape": (action_dim,),
        "num_envs":     num_envs,
        "device":       "cpu",
        "gamma":        0.9,
        "n_step":       1,
        "batch_size":   64,
        "gradient_steps": 2,
        "policy_delay": 1 if sac else 2,
        "max_grad_norm": 1.0,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "target": {
            "tau": 0.05,
            "update_freq": 1,
            "reduction": "min",
            "policy_source": "live" if sac else "lagged",
            "action_noise": None if sac else {"std": 0.2, "clip": 0.5},
        },
        "entropy": (
            {"enabled": True, "tune": True, "init_alpha": 0.2,
             "target_entropy": None, "n_step_correction": "none",
             "alpha_max": None,
             "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}}
            if sac else {"enabled": False}
        ),
        "normalization": {
            "obs":    {"enabled": True, "clip": 5.0},
            "reward": {"enabled": False},
        },
    }
    cfg.update(overrides)
    return cfg


def make_recurrent_q_critic_cfg(obs_dim: int, action_dim: int, *,
                                lstm_units: int = 16, num_critics: int = 2,
                                obs_key: str = "obs", hidden_dims=(32,),
                                lr: float = 3e-4, num_atoms: Optional[int] = None,
                                v_min: float = -10.0, v_max: float = 10.0) -> dict:
    """Recurrent critic graph: obs -> LSTM -> concat(emb, action) -> MLP -> value.

    The action joins after the recurrence, which QCritic enforces: the state must
    encode the observation history alone. It must still pass through a
    nonlinearity before the value, or Q is affine in the action and dQ/da is one
    constant vector for every state — the actor then gets the same ascent
    direction everywhere and collapses to a constant action.

    ``num_atoms`` swaps the scalar head for the categorical one, as it does in
    :func:`make_q_critic_cfg`; the window then carries a trailing atom axis
    through the bootstrap gather and the projection.
    """
    hidden_dims = list(hidden_dims)
    if num_atoms is None:
        q_head = {
            "type": "LinearValueHeadBlock",
            "inputs": {"emb": "q_head_in"},
            "outputs": {"value": "value"},
            "input_dim": hidden_dims[-1],
        }
    else:
        q_head = {
            "type": "CategoricalValueHeadBlock",
            "inputs": {"emb": "q_head_in"},
            "outputs": {"value": "value"},
            "input_dim": hidden_dims[-1],
            "num_atoms": num_atoms,
            "v_min": v_min,
            "v_max": v_max,
        }
    return {
        "num_critics": num_critics,
        "normalize_input": False,
        "optimizer": {"type": "torch.optim.Adam", "lr": lr},
        "obs_specs": {obs_key: {"shape": [obs_dim], "dtype": "float32"}},
        "graph": {
            "encoder": {
                "type": "LSTMEncoderBlock",
                "inputs": {"x": obs_key, "dones": "_dones"},
                "predict_inputs": {"x": obs_key},
                "outputs": {"embedding": "q_emb"},
                "input_dim": obs_dim,
                "lstm_units": lstm_units,
                "lstm_layers": 1,
                "mlp_units": [],
                "activation": "elu",
                "layer_norm": False,
                "before_mlp": True,
                "concat_input": False,
                "concat_output": False,
            },
            "fuse": {"type": "ConcatBlock",
                     "inputs": ["q_emb", "action"],
                     "outputs": ["q_fused"]},
            "post": {"type": "MLPEncoderBlock",
                "interlayer_norm": False, "first_activation": None,
                     "inputs": ["q_fused"],
                     "outputs": {"embedding": "q_head_in"},
                     "input_dim": lstm_units + action_dim,
                     "hidden_dims": hidden_dims,
                     "activation": "elu"},
            "q_head": q_head,
        },
    }


def make_recurrent_off_policy(
    obs_dim: int,
    action_dim: int,
    num_envs: int = 4,
    *,
    policy_loss: str = "sac",
    state_init: str = "stored",
    critic_state_init: str = "zero",
    seq_length: int = 4,
    burn_in: int = 4,
    capacity_per_env: int = 64,
    lstm_units: int = 16,
    lr: float = 3e-4,
    q_critic_cfg: Optional[dict] = None,
    num_atoms: Optional[int] = None,
    v_min: float = -10.0,
    v_max: float = 10.0,
    dist_ctx=None,
    device: str = "cpu",
    q_optimizer: Optional[dict] = None,
    **cfg_overrides,
):
    """LSTM actor + LSTM critic ensemble on a replay ring.

    ``device`` places the ring, the policy and the algorithm (the recording tests run on CUDA);
    ``q_optimizer`` replaces the critic's optimizer block (capturable + fused Adam for a
    recording), as in :func:`make_off_policy`. Returns ``(algo, policy, buffer)``.
    """
    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.models.policies.composed import ComposedPolicy

    sac = policy_loss == "sac"
    policy_cfg = make_lstm_policy_cfg(
        obs_dim, action_dim, lstm_units=lstm_units,
        sigma_mode="predicted_diagonal" if sac else "fixed",
        fixed_sigma=None if sac else 0.1,
        log_std_bounds=(-5.0, 2.0),
    )
    del policy_cfg["graph"]["value_head"]
    head = policy_cfg["graph"]["action_head"]
    head["squash"] = "tanh" if sac else "truncated"
    head["action_bounds"] = [-1.0, 1.0]
    if not sac:
        head["tanh_loc"] = True
    head["predict_outputs"]["mode"] = "mode"
    policy = ComposedPolicy(policy_cfg, num_envs=num_envs)

    replay = _replay_block(cfg_overrides)
    buffer = SlotBuffer(
        horizon=RECURRENT_HORIZON,
        slots_per_round=num_envs,
        device=device,
        capacity_slots=max(1, capacity_per_env // RECURRENT_HORIZON) * num_envs,
        min_complete_slots=replay["min_complete_slots"],
        replay_rules=ReplayRules.from_config(replay),
    )
    cfg_overrides.setdefault("optimizer", {"type": "torch.optim.Adam", "lr": lr})
    cfg_overrides.setdefault("device", device)
    # setdefault, so a test can pass recurrent=None to exercise the guard.
    cfg_overrides.setdefault(
        "recurrent",
        {
            "seq_length": seq_length,
            "burn_in": burn_in,
            "state_init": state_init,
            "critic_state_init": critic_state_init,
        },
    )
    cfg = make_off_policy_algo_cfg(
        obs_dim, action_dim, num_envs, policy_loss=policy_loss, **cfg_overrides
    )
    if cfg.get("entropy", {}).get("tune"):
        cfg["entropy"].setdefault("optimizer", {"type": "torch.optim.Adam", "lr": lr})
    q_cfg = q_critic_cfg or make_recurrent_q_critic_cfg(
        obs_dim,
        action_dim,
        lstm_units=lstm_units,
        lr=lr,
        num_atoms=num_atoms,
        v_min=v_min,
        v_max=v_max,
    )
    if q_optimizer is not None:
        q_cfg["optimizer"] = q_optimizer
    policy.to(device)
    algo = OffPolicy(policy, buffer, cfg, q_critic_cfg=q_cfg, dist_ctx=dist_ctx)
    return algo, policy, buffer


def make_off_policy(
    obs_dim: int,
    action_dim: int,
    num_envs: int = 4,
    *,
    policy_loss: str = "sac",
    capacity_per_env: int = 64,
    hidden_dims=(32, 32),
    critic_obs_dim: Optional[int] = None,
    lr: float = 3e-4,
    shared_trunk: Optional[bool] = None,
    num_atoms: Optional[int] = None,
    v_min: float = -10.0,
    v_max: float = 10.0,
    interlayer_norm: bool = False,
    device: str = "cpu",
    q_optimizer: Optional[dict] = None,
    q_critic_cfg: Optional[dict] = None,
    dist_ctx=None,
    window_mode: str = "default",
    sampling_mode: str = "icdf",
    trunk_optimizer: Optional[dict] = None,
    **cfg_overrides,
):
    """Create policy + replay buffer + :class:`OffPolicy`.

    ``critic_obs_dim`` builds an asymmetric critic reading a privileged
    ``critic_obs`` slice; the default is a symmetric critic reading the very
    observations the actor already stores. ``lr`` sets actor, critic and
    temperature alike — both reference implementations keep η_π = η_Q, and a
    critic that lags the actor makes the actor chase a badly-fit Q.

    Returns ``(algo, policy, buffer)``.
    """
    from dex_rl.algos.off_policy import OffPolicy

    sac = policy_loss == "sac"
    policy = make_policy(
        obs_dim, action_dim, hidden_dims=list(hidden_dims), num_envs=num_envs,
        value_head=False,
        sigma_mode="predicted_diagonal" if sac else "fixed",
        fixed_sigma=None if sac else 0.1,
        log_std_bounds=(-5.0, 2.0),
        squash="tanh" if sac else "truncated",
        tanh_loc=not sac,
        action_bounds=[-1.0, 1.0],
        sampling_mode=sampling_mode,
    )
    if q_critic_cfg is not None:
        # A supplied graph, as `make_recurrent_off_policy` already allows — the
        # pairing guards need to be reachable from the flat fixture too.
        q_cfg = q_critic_cfg
    elif shared_trunk is None:
        q_cfg = make_q_critic_cfg(
            critic_obs_dim if critic_obs_dim else obs_dim, action_dim,
            hidden_dims=hidden_dims, lr=lr,
            obs_key="critic_obs" if critic_obs_dim else "obs",
            num_atoms=num_atoms, v_min=v_min, v_max=v_max,
            interlayer_norm=interlayer_norm,
        )
    else:
        # ``shared_trunk`` carries the detach setting; the trunk is the policy's
        # own encoder, so the embedding width is its last hidden layer.
        q_cfg = make_shared_trunk_q_critic_cfg(
            list(hidden_dims)[-1], action_dim, hidden_dims=hidden_dims, lr=lr,
            detach=shared_trunk,
        )
    if q_optimizer is not None:
        # CUDA-graph capture needs `capturable` (and `fused` for the device-side
        # non-finite skip), which the default block does not carry.
        q_cfg["optimizer"] = q_optimizer
    if trunk_optimizer is not None:
        q_cfg["shared_trunk"]["optimizer"] = trunk_optimizer  # same contract for the trunk's
    replay = _replay_block(cfg_overrides)
    buffer = SlotBuffer(
        horizon=FF_HORIZON,
        slots_per_round=num_envs,
        device=device,
        capacity_slots=max(1, capacity_per_env // FF_HORIZON) * num_envs,
        min_complete_slots=replay["min_complete_slots"],
        replay_rules=ReplayRules.from_config(replay),
        window_mode=window_mode,
    )
    cfg_overrides.setdefault("optimizer", {"type": "torch.optim.Adam", "lr": lr})
    cfg_overrides.setdefault("device", device)
    legacy_knob = cfg_overrides.pop("warmup_transitions_in_algo_cfg", False)
    legacy_capacity = cfg_overrides.pop("replay_capacity_in_algo_cfg", False)
    cfg = make_off_policy_algo_cfg(
        obs_dim, action_dim, num_envs, policy_loss=policy_loss, **cfg_overrides
    )
    if legacy_knob:
        cfg["warmup_transitions"] = 8  # the removed knob, to prove it raises
    if legacy_capacity:
        cfg["replay_capacity"] = 8  # moved to buffer.capacity_slots
    if cfg.get("entropy", {}).get("tune"):
        cfg["entropy"].setdefault("optimizer", {"type": "torch.optim.Adam", "lr": lr})
    policy.to(device)
    algo = OffPolicy(policy, buffer, cfg, q_critic_cfg=q_cfg, dist_ctx=dist_ctx)
    return algo, policy, buffer



def fill_replay(buffer, num_envs: int, obs_dim: int, action_dim: int, *,
                rows: int = 48, device: str = "cpu",
                seed: Optional[int] = 1) -> None:
    """Write ``rows`` synthetic non-terminal steps, in whole rounds of the
    buffer's horizon, so the buffer can sample.

    The shape every off-policy test needs, without running a collector. Every
    declared per-step field is written (the buffer insists), with the shape
    its declaration gives it."""
    if seed is not None:
        torch.manual_seed(seed)
    T = buffer.T
    if rows % T:
        raise ValueError(f"rows={rows} must be whole rounds of horizon T={T}")
    def step():
        out = {
            "obs": torch.randn(num_envs, obs_dim, device=device),
            "action": torch.randn(num_envs, action_dim, device=device).clamp(-1.0, 1.0),
            "reward": torch.randn(num_envs, device=device),
            "done": torch.zeros(num_envs, dtype=torch.bool, device=device),
            "terminated": torch.zeros(num_envs, dtype=torch.bool, device=device),
            "truncated": torch.zeros(num_envs, dtype=torch.bool, device=device),
        }
        for key in buffer.timestep_keys - set(out):
            field = buffer._tensors[key]
            out[key] = torch.randn(num_envs, *field.shape[2:], device=device).to(field.dtype)
        return {k: v for k, v in out.items() if k in buffer.timestep_keys}
    for r in range(rows // T):
        handle = buffer.begin_rollout(policy_version=r)
        for _ in range(T):
            buffer.add_timestep(handle, **step())
        buffer.end_rollout(handle)

def make_critic_cfg(critic_dim: int, hidden_dims=(32,),
                         activation: str = "elu") -> dict:
    """Build a graph-shaped feedforward priv-critic config.

    Mirrors the legacy ``ValueNet(MLPBackbone(...))`` topology used in
    most priv-critic tests.
    """
    hidden_dims = list(hidden_dims)
    emb_dim = hidden_dims[-1] if hidden_dims else critic_dim
    return {
        "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4},
        "obs_specs": {
            "critic_obs": {"shape": [critic_dim], "dtype": "float32"},
        },
        "graph": {
            "encoder": {
                "type": "MLPEncoderBlock",
                "interlayer_norm": False, "first_activation": None,
                "inputs": ["critic_obs"],
                "outputs": {"embedding": "priv_emb"},
                "input_dim": critic_dim,
                "hidden_dims": hidden_dims,
                "activation": activation,
            },
            "value_head": {
                "type": "LinearValueHeadBlock",
                "inputs": {"emb": "priv_emb"},
                "outputs": {"value": "value"},
                "input_dim": emb_dim,
            },
        },
    }


def make_critic(critic_dim: int, hidden_dims=(32,),
                     activation: str = "elu", device: str = "cpu"):
    """Build a feedforward priv-critic ``BlockGraph`` for tests."""
    cfg = make_critic_cfg(critic_dim, hidden_dims, activation)
    return build_critic_from_config(
        cfg, critic_obs_dim=critic_dim, num_envs=1, device=device)


# Back-compat alias: pre-BlockGraph tests referenced ``DummyCritic`` as
# a 1-arg constructor for a minimal asymmetric critic. Post-merge that
# role is filled by ``make_critic`` — same call shape, same
# returned object (a BlockGraph). Keep the alias so older tests
# (``test_required_terminal_value``, ``test_ddp_ipc_compat``) continue
# to import what they expect.
DummyCritic = make_critic


def make_q_critic_cfg(obs_dim: int, action_dim: int, hidden_dims=(32,),
                      *, num_critics: int = 2, obs_key: str = "obs",
                      normalize_input: bool = False, lr: float = 3e-4,
                      num_atoms: Optional[int] = None,
                      v_min: float = -10.0, v_max: float = 10.0,
                      interlayer_norm: bool = False) -> dict:
    """Build a ``q_critic:`` config block: concat(obs, action) → MLP → value.

    The Q network is ordinary block wiring — no Q-specific block type. Passing
    ``num_atoms`` swaps the scalar head for the categorical one, which is the
    whole of what selects a distributional critic.
    """
    hidden_dims = list(hidden_dims)
    input_dim = obs_dim + action_dim
    emb_dim = hidden_dims[-1] if hidden_dims else input_dim
    if num_atoms is None:
        q_head = {
            "type": "LinearValueHeadBlock",
            "inputs": {"emb": "q_emb"},
            "outputs": {"value": "value"},
            "input_dim": emb_dim,
        }
    else:
        q_head = {
            "type": "CategoricalValueHeadBlock",
            "inputs": {"emb": "q_emb"},
            "outputs": {"value": "value"},
            "input_dim": emb_dim,
            "num_atoms": num_atoms,
            "v_min": v_min,
            "v_max": v_max,
        }
    return {
        "num_critics": num_critics,
        "normalize_input": normalize_input,
        "optimizer": {"type": "torch.optim.Adam", "lr": lr},
        "obs_specs": {obs_key: {"shape": [obs_dim], "dtype": "float32"}},
        "graph": {
            "concat": {
                "type": "ConcatBlock",
                "inputs": [obs_key, "action"],
                "outputs": ["q_in"],
            },
            "encoder": {
                "type": "MLPEncoderBlock",
                "first_activation": None,
                "inputs": ["q_in"],
                "outputs": {"embedding": "q_emb"},
                "input_dim": input_dim,
                "hidden_dims": hidden_dims,
                "activation": "elu",
                "interlayer_norm": interlayer_norm,
            },
            "q_head": q_head,
        },
    }


def make_shared_trunk_q_critic_cfg(emb_dim: int, action_dim: int,
                                   hidden_dims=(32,), *, num_critics: int = 2,
                                   detach: bool = True, block: str = "encoder",
                                   output: str = "emb", lr: float = 3e-4) -> dict:
    """A ``q_critic:`` block that reads the actor's trunk embedding.

    The critic declares no obs of its own — the trunk reads them — so its graph
    starts at the action fusion. The post-fusion MLP is not optional: wired
    straight into the head, Q would be affine in the action and construction
    raises.
    """
    hidden_dims = list(hidden_dims)
    fused_dim = emb_dim + action_dim
    head_dim = hidden_dims[-1] if hidden_dims else fused_dim
    return {
        "num_critics": num_critics,
        "optimizer": {"type": "torch.optim.Adam", "lr": lr},
        "shared_trunk": {"block": block, "output": output, "detach": detach},
        "graph": {
            "fuse": {
                "type": "ConcatBlock",
                "inputs": [output, "action"],
                "outputs": ["q_fused"],
            },
            "post": {
                "type": "MLPEncoderBlock",
                "interlayer_norm": False, "first_activation": None,
                "inputs": ["q_fused"],
                "outputs": {"embedding": "q_head_in"},
                "input_dim": fused_dim,
                "hidden_dims": hidden_dims,
                "activation": "elu",
            },
            "q_head": {
                "type": "LinearValueHeadBlock",
                "inputs": {"emb": "q_head_in"},
                "outputs": {"value": "value"},
                "input_dim": head_dim,
            },
        },
    }


def make_lstm_critic_cfg(
    critic_dim: int,
    *,
    lstm_units: int = 16,
    lstm_layers: int = 1,
    mlp_units=(),
    activation: str = "elu",
    layer_norm: bool = True,
    before_mlp: bool = True,
    concat_input: bool = False,
    concat_output: bool = False,
) -> dict:
    """Build a graph-shaped recurrent priv-critic config."""
    if before_mlp:
        emb_dim = mlp_units[-1] if mlp_units else lstm_units
        if concat_output and not mlp_units:
            emb_dim = lstm_units + critic_dim
    else:
        emb_dim = lstm_units + critic_dim if concat_output else lstm_units
    return {
        "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4},
        "obs_specs": {
            "critic_obs": {"shape": [critic_dim], "dtype": "float32"},
        },
        "graph": {
            "encoder": {
                "type": "LSTMEncoderBlock",
                "inputs": {"x": "critic_obs", "dones": "_dones"},
                "predict_inputs": {"x": "critic_obs"},
                "outputs": {"embedding": "priv_emb"},
                "input_dim": critic_dim,
                "lstm_units": lstm_units,
                "lstm_layers": lstm_layers,
                "mlp_units": list(mlp_units),
                "activation": activation,
                "layer_norm": layer_norm,
                "before_mlp": before_mlp,
                "concat_input": concat_input,
                "concat_output": concat_output,
            },
            "value_head": {
                "type": "LinearValueHeadBlock",
                "inputs": {"emb": "priv_emb"},
                "outputs": {"value": "value"},
                "input_dim": emb_dim,
            },
        },
    }


def make_lstm_critic(critic_dim: int, *, num_envs: int = 1,
                          device: str = "cpu", **kwargs):
    """Build a recurrent priv-critic ``BlockGraph`` for tests."""
    cfg = make_lstm_critic_cfg(critic_dim, **kwargs)
    return build_critic_from_config(
        cfg, critic_obs_dim=critic_dim, num_envs=num_envs, device=device)


def make_rnd_graph_cfg(obs_key: str, obs_dim: int, hidden_dims,
                       embed_dim: int = 16) -> dict:
    """Single-MLP embedding graph for an RND target or predictor network."""
    return {
        "embed": {
            "type": "MLPHeadBlock",
            "input_dim": obs_dim,
            "output_dim": embed_dim,
            "hidden_dims": list(hidden_dims),
            "activation": "elu",
            "inputs": {"emb": obs_key},
            "outputs": {"prediction": "rnd_emb"},
        }
    }


def make_rnd_cfg(obs_dim: int, obs_key: str = "obs", weight: float = 0.5,
                 predictor_update: str | None = "first_epoch") -> dict:
    """A complete ``algo_cfg.exploration`` block for RND over one obs key."""
    return {
        "type": "dex_rl.algos.exploration.rnd.RND",
        "weight": weight,
        "obs_specs": {obs_key: "???"},
        "obs_clip": 5.0,
        "reward_normalization": {"enabled": True, "mode": "return_std",
                                 "g_max": float("inf"), "clip": None},
        "update_proportion": 1.0,
        # ``None`` omits the key (IntrinsicRewardModule.predictor_update: on-policy only).
        **({"predictor_update": predictor_update} if predictor_update is not None else {}),
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "target_graph": make_rnd_graph_cfg(obs_key, obs_dim, [32]),
        "predictor_graph": make_rnd_graph_cfg(obs_key, obs_dim, [32, 32]),
    }


# ---------------------------------------------------------------------------
# weight_init checks (shared by tests/test_weight_init.py and tests/test_weight_init_recorded.py)
# ---------------------------------------------------------------------------

def linears(module: torch.nn.Module) -> list[torch.nn.Linear]:
    return [m for m in module.modules() if isinstance(m, torch.nn.Linear)]


def reached_linears(module: torch.nn.Module) -> list[torch.nn.Linear]:
    """The Linears ``apply_weight_init(..., "orthogonal")`` re-initializes: every ``nn.Linear`` outside an
    ``nn.MultiheadAttention`` (skipped whole by the pass) that does not declare ``preserve_weight``."""
    skipped = {id(m) for attn in module.modules() if isinstance(attn, torch.nn.MultiheadAttention) for m in attn.modules()}
    return [m for m in linears(module) if id(m) not in skipped and not getattr(m, "preserve_weight", False)]


def is_orthonormal(w: torch.Tensor) -> bool:
    q = w if w.shape[0] <= w.shape[1] else w.T
    return torch.allclose(q @ q.T, torch.eye(q.shape[0]), atol=1e-5)


def assert_orthogonal(module: torch.nn.Module, *, reached_only: bool = False) -> None:
    """Every Linear (or, with ``reached_only``, every Linear the orthogonal pass reaches) has orthonormal weights and a zero bias."""
    layers = reached_linears(module) if reached_only else linears(module)
    assert layers, "no Linear to check"
    for m in layers:
        assert is_orthonormal(m.weight), f"{m} is not orthonormal"
        if m.bias is not None:
            assert torch.equal(m.bias, torch.zeros_like(m.bias)), f"{m} bias is not zero"
