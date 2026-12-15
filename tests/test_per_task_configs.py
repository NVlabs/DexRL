"""Smoke test: every ``configs/<task>/dex_rl_ppo_cfg.yaml`` builds.

For each task config, load through :class:`TrainingRunConfig`, resolve
placeholders against a synthetic :class:`EnvInfo`, then build the policy
and (when present) the asymmetric critic. Confirms the YAML is
consistent with the BlockGraph factory pipeline without requiring Isaac
Lab.

Catches stale legacy-shape configs, broken graph wiring, and missing
``${...}`` substitutions before training jobs hit a real env.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from dex_rl.config import TrainingRunConfig
from dex_rl.models.factory import build_critic, build_policy
from dex_rl.utils.env import EnvInfo
from dex_rl.utils.lr_scheduler import build_lr_scheduler
from dex_rl.utils.optim import build_optimizer

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
CONFIG_PATHS = sorted(CONFIGS_DIR.glob("*/dex_rl_ppo_cfg.yaml")) + sorted(
    CONFIGS_DIR.glob("*/dex_rl_ppo_sigma_*.yaml"))   # the sigma-mode examples build too
ALL_CONFIG_PATHS = sorted(CONFIGS_DIR.glob("*/dex_rl_*.yaml"))


@pytest.mark.parametrize(
    "config_path",
    ALL_CONFIG_PATHS,
    ids=[f"{p.parent.name}/{p.stem}" for p in ALL_CONFIG_PATHS],
)
def test_every_shipped_config_spells_its_host_block_and_only_nondefault_replay_keys(config_path: Path):
    """Shipped YAMLs write the host ``buffer:`` block in full (it is mechanism with
    no algorithm-side default) and state only the replay keys that differ from the
    algorithm's ``REPLAY_DEFAULTS``: SAC/TD3 must state ``min_complete_slots`` (no
    default exists); an on-policy config must not. Restating a default is noise the
    algorithm file already documents."""
    import dex_rl  # noqa: F401  registers the algorithms
    from dex_rl.algos.registry import get_algorithm_class
    from neural_blocks.utils.yaml_load import load_yaml
    data = load_yaml(config_path) or {}
    algo_cfg = data["algo_cfg"]
    cls = get_algorithm_class(data["algorithm"])
    on_policy = data["algorithm"] in ("ppo", "dagger")
    assert {"capacity_slots", "learner_read", "window_mode"} <= set(data.get("buffer", {})), config_path
    replay = dict(algo_cfg.get("replay") or {})
    restated = {k for k, v in replay.items() if cls.REPLAY_DEFAULTS.get(k) == v}
    if cls.SAMPLING_BY_RETENTION and replay.get("sampling") == cls.SAMPLING_BY_RETENTION[False] \
            and "retention" not in replay:
        restated.add("sampling")
    assert not restated, (config_path, restated)
    assert algo_cfg.get("planner") != cls.PLANNER_DEFAULT, config_path
    if on_policy:
        assert "batch_slots" in data["buffer"], config_path
        assert "min_complete_slots" not in replay, config_path
    else:
        assert "min_complete_slots" in replay and "batch_slots" not in data["buffer"], config_path
    stale = {"reward_scale", "obs_clip", "normalize_obs", "normalize_value", "value_clip",
             "ignore_keys_normalize_input", "lr", "lr_schedule", "learning_rate"} & set(algo_cfg)
    assert not stale, (config_path, stale)


@pytest.mark.parametrize(
    "config_path",
    CONFIG_PATHS,
    ids=[f"{p.parent.name}/{p.stem}" for p in CONFIG_PATHS],
)
def test_per_task_config_builds(config_path: Path):
    from neural_blocks.utils.yaml_load import load_yaml
    data = load_yaml(config_path) or {}

    exp = TrainingRunConfig.from_yaml(data)
    exp.set_env_info(EnvInfo(
        obs_dim=42,
        action_dim=8,
        critic_obs_dim=244,
        # Provide every per-key obs slot used by any config in the corpus
        # (cnn_aux declares depth + proprio).
        obs_groups={"obs": ["obs"], "depth": ["depth"], "proprio": ["proprio"]},
        obs_space_shapes={
            "obs": (42,),
            "depth": (1, 120, 160),
            "proprio": (159,),
        },
    ))
    exp.resolve_env_info()

    build_policy(exp.policy, num_envs=exp.num_envs, device="cpu")

    if exp.critic:
        build_critic(
            exp.critic, critic_obs_dim=244,
            num_envs=exp.num_envs, device="cpu",
        )

    # LR config schema: nested optimizer/lr_scheduler blocks that construct cleanly.
    name = config_path.parent.name
    algo_cfg = exp.algo_cfg
    assert "optimizer" in algo_cfg and "lr" in algo_cfg["optimizer"], \
        f"{name}: algo_cfg must declare an optimizer block with lr"
    params = [torch.nn.Parameter(torch.zeros(1))]
    opt = build_optimizer(params, algo_cfg["optimizer"])
    build_lr_scheduler(opt, algo_cfg.get("lr_scheduler"),
                       num_updates=int(algo_cfg.get("num_updates", 0)))
    if exp.critic:
        pc = exp.critic
        assert "optimizer" in pc and "learning_rate" not in pc, \
            f"{name}: critic must use a nested optimizer block (not learning_rate)"


OFF_POLICY_PATHS = sorted(
    path for pattern in ("*/dex_rl_sac*_cfg.yaml", "*/dex_rl_td3*_cfg.yaml")
    for path in CONFIGS_DIR.glob(pattern)
)


# Width of every curiosity key the synthetic env reports beside the policy's: arbitrary, the
# corpus checks that each declared key resolves and builds, not the task's real widths.
SYNTHETIC_KEY_WIDTH = 6


@pytest.mark.parametrize(
    "config_path",
    OFF_POLICY_PATHS,
    ids=[f"{p.parent.name}-{p.stem[len('dex_rl_'):-len('_cfg')]}"
         for p in OFF_POLICY_PATHS],
)
def test_per_task_off_policy_config_builds(config_path: Path):
    """Every shipped SAC / TD3 config resolves and constructs the real algorithm.

    Covers what only the full construction path can: ``action_bounds: ???``
    filled from ``clip_actions``, the Q graph's ``${eval:...}`` input width, and
    the required ``target`` / ``entropy`` blocks.
    """
    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.algos.registry import assemble_buffer
    from neural_blocks.utils.yaml_load import load_yaml

    obs_dim, action_dim, num_envs = 42, 8, 16
    data = load_yaml(config_path) or {}
    exp = TrainingRunConfig.from_yaml(data)
    exp.num_envs = num_envs
    exp.device = "cpu"
    # An asymmetric config declares critic_obs_dim and its critics read a
    # privileged slice the actor never sees; a symmetric one leaves it unset and
    # the critics reuse the actor's own obs. Feeding a width to the first and
    # zero to the second is what makes both shapes real here — every off-policy
    # config was symmetric until the shadow-hand ones, so the asymmetric path
    # had never been constructed.
    critic_obs_dim = obs_dim + 11 if "critic_obs_dim" in data else 0
    # What a flat Isaac Lab env actually reports: the observation space key is
    # "policy" (detect_obs_groups -> {"obs": ["policy"]}) while the *bus* key the
    # graph reads is "obs", because ObsConfig.extract aliases the two. Feeding
    # the bus key here instead would let a config that only works on paper pass.
    obs_groups = {"obs": ["policy"]}
    obs_space_shapes = {"policy": (obs_dim,)}
    if critic_obs_dim:
        obs_groups["critic_obs"] = ["critic"]
        obs_space_shapes["critic"] = (critic_obs_dim,)
    # A curiosity key outside the policy's is an env-exposed key the exploration module
    # resolves against the env's shape map; it gets the synthetic width, since this corpus
    # exercises that every declared key resolves and builds, not the task's real widths (the
    # RND networks take any input width).
    if "exploration" in data["algo_cfg"]:
        for key in data["algo_cfg"]["exploration"]["obs_specs"]:
            if key not in obs_space_shapes and key != "critic_obs":
                obs_space_shapes[key] = (SYNTHETIC_KEY_WIDTH,)
    exp.set_env_info(EnvInfo(
        obs_dim=obs_dim, action_dim=action_dim, critic_obs_dim=critic_obs_dim,
        obs_groups=obs_groups,
        obs_space_shapes=obs_space_shapes,
    ))
    exp.resolve_env_info()

    head = exp.policy["graph"]["action_head"]
    assert head["action_bounds"] == [-exp.clip_actions, exp.clip_actions], \
        f"{config_path.parent.name}: action_bounds must come from clip_actions"
    assert head["squash"] != "none", "off-policy actors must be bounded"
    assert "value_head" not in exp.policy["graph"], \
        "an off-policy actor's value lives in the Q critics"

    policy = build_policy(exp.policy, num_envs=num_envs, device="cpu")
    # The shipped rings are production sizings (8.4M transitions on the shadow
    # tasks) and this corpus test allocates every config's for real — the CI
    # runner's 16 GiB cgroup OOM-killed the suite when the corpus grew.
    # Capacity is a sizing, not a wiring property; 1024 rows per env still
    # tiles every shipped seq_length and covers every shipped rollout_horizon,
    # so all assembly cross-checks keep their teeth.
    exp.buffer["capacity_slots"] = min(int(exp.buffer["capacity_slots"]), 64 * num_envs)
    exp.algo_cfg["replay"]["min_complete_slots"] = min(
        int(exp.algo_cfg["replay"]["min_complete_slots"]), num_envs)
    buffer = assemble_buffer(exp.algorithm, exp=exp, device="cpu")
    # The tuned configs ship the recorded, compiled gradient step (algo_cfg.cuda_graph / compile_mode),
    # which the runner refuses on a CPU device -- a recording opens a CUDA side stream. This corpus test
    # checks construction, not execution, so it builds eagerly, as validate_cfg does. The one contract a
    # recording imposes on the YAML itself is checked here first, since switching the recording off would
    # otherwise hide it from the CPU suite: every optimizer the recorded steps drive must be fused and
    # capturable (src/dex_rl/utils/optim.py::require_capturable_fused refuses anything else at registration).
    # The blocks walked here are the step owners Algorithm.optimizer_step_owners walks: the algorithm's
    # actor and entropy optimizers, the Q critic's, and the exploration module's when the config has one.
    if exp.algo_cfg.get("cuda_graph"):
        optimizer_blocks = {"algo_cfg.optimizer": exp.algo_cfg.get("optimizer"),
                            "q_critic.optimizer": (exp.q_critic or {}).get("optimizer")}
        entropy = exp.algo_cfg.get("entropy") or {}
        if entropy.get("enabled") and entropy.get("tune", True):
            optimizer_blocks["algo_cfg.entropy.optimizer"] = entropy.get("optimizer")
        if "exploration" in exp.algo_cfg:
            optimizer_blocks["algo_cfg.exploration.optimizer"] = exp.algo_cfg["exploration"].get("optimizer")
        for name, block in optimizer_blocks.items():
            assert block, f"{config_path.parent.name}: {name} missing under cuda_graph: true"
            assert block.get("fused") is True and block.get("capturable") is True, \
                f"{config_path.parent.name}: {name} must set fused: true and capturable: true under cuda_graph: true, got {block}"
    exp.algo_cfg["cuda_graph"] = False
    exp.algo_cfg["compile_mode"] = None
    algo = OffPolicy(policy, buffer, exp.algo_cfg,
                     q_critic_cfg=exp.q_critic)
    assert algo.policy_loss == exp.algorithm
    # Wiring: the shipped config trains on the SlotBuffer through the knobs it
    # spells — no other buffer exists — and its strategy is the one named in
    # algo_cfg.replay.sampling.
    from dex_rl.buffers import SlotBuffer
    assert type(buffer) is SlotBuffer and algo.buffer is buffer
    assert type(algo.sampling).__name__ == exp.algo_cfg["replay"]["sampling"]
    assert type(buffer.replay_rules.retention).__name__ == exp.algo_cfg["replay"]["retention"]
    assert buffer.min_complete_slots == exp.algo_cfg["replay"]["min_complete_slots"]
    assert algo.q_critic.num_critics >= 2, "twin critics are the baseline"
    # An asymmetric critic reads a field the actor does not store, so the ring
    # has to carry it and the collector has to be told to assemble it.
    if critic_obs_dim:
        assert "critic_obs" in buffer.declared_keys, \
            "an asymmetric critic's obs must be declared on the ring"
        assert algo.rollout_policy.critic_obs_keys == ["critic_obs"]

    # A recurrent config must line up end to end: policy, update and the window
    # arithmetic the ring performs.
    assert algo.is_recurrent == policy.is_recurrent
    # The CRITIC may be feed-forward under a recurrent actor, and should be
    # whenever it is privileged: it reads the true state the actor is inferring,
    # so it has nothing to remember. The reverse is what cannot work, and the
    # algorithm rejects it at construction.
    assert not (algo.q_critic.is_recurrent and not policy.is_recurrent)
    if algo.is_recurrent:
        assert buffer.T % algo.stride == 0, \
            "a slot must tile the snapshot stride so every window start has a snapshot"
        assert any(k.startswith("_rnn_") for k in buffer.declared_keys) == \
            (algo.state_init == "stored")
        # Window starts sit on the stride grid, not the window width — a
        # horizon shorter than seq_length is legal as long as every stride
        # boundary lands on a rollout boundary (assembly enforces the same).
        assert exp.rollout_horizon % algo.stride == 0, \
            "the rollout must tile the stride or snapshots land mid-window"

    _assert_metadata_serializes(exp, config_path)
    _run_one_update(algo, buffer, obs_dim, action_dim, num_envs)
    assert int(buffer.metadata().transitions_drawn.sum()) > 0, \
        "the gradient step must have drawn through Buffer.sample / sample_sequences"


def _assert_metadata_serializes(exp, config_path: Path) -> None:
    """``save_metadata`` dumps ``exp.to_dict()`` once the algorithm exists.

    Constructing the algorithm is not enough to catch this. The algorithm makes the
    caller's dict the effective config — PPO/DAgger fill defaults in place,
    OffPolicy's ``_backfill_resolved_cfg`` writes every unset field back off the
    *instance* — so a field whose attribute is not of the declared type puts a live
    Python object into the dict that gets serialized. ``amp_dtype`` did exactly that — the config names a
    dtype and the attribute holds one — and it killed every PPO and off-policy
    run at startup, ~50s in, after Isaac had already come up.
    """
    import yaml

    try:
        yaml.safe_dump(exp.to_dict(), default_flow_style=False, sort_keys=False)
    except Exception as exc:
        serializable = (str, int, float, bool, list, dict, tuple, type(None))
        offenders = [f"algo_cfg.{key} = {value!r} ({type(value).__name__})"
                     for key, value in exp.algo_cfg.items()
                     if not isinstance(value, serializable)]
        raise AssertionError(
            f"{config_path.parent.name}: save_metadata would fail on this config "
            f"— {type(exc).__name__}: {exc}. Non-serializable algo_cfg values: "
            f"{offenders or 'none at the top level'}") from exc


def _run_one_update(algo, buffer, obs_dim, action_dim, num_envs):
    """Fill the ring with synthetic steps and take a real gradient step.

    Constructing the algorithm only proves the config parses. Every failure the
    cartpole smoke actually hit lived past construction, so the config corpus is
    driven one update deep here — cheap, and it runs without Isaac.
    """
    # The ring only ever holds `span` rows here, so a shipped batch (32768 flat,
    # or 1024 windows through a 1024-unit LSTM) just resamples those same rows
    # thousands of times — 136s of arithmetic that proves nothing the wiring
    # doesn't. What this drives is shapes and wiring, which are batch-independent.
    # `gradient_steps` is left alone so the policy_delay gate is still reached.
    algo.batch_size = min(algo.batch_size, 32)
    from dex_rl.collectors.local import LocalCollector

    specs = {**algo.policy.obs_specs, **algo.q_critic.obs_specs}
    # The env wrapper forwards a curiosity key the env exposes beside the policy's into the
    # same observation dict; the synthetic env emits what that forwarding delivers, so the
    # collector's producer check sees every declared field.
    if algo.exploration is not None:
        specs.update({k: algo.exploration.obs_specs[k] for k in algo.collection_passthrough_keys})

    class SyntheticEnv:
        observation_space = action_space = None

        def reset(self):
            return {key: torch.randn(num_envs, *spec.shape) for key, spec in specs.items()}, {}

        def step(self, action):
            obs, info = self.reset()
            return obs, torch.randn(num_envs), torch.zeros(num_envs, dtype=torch.bool), \
                torch.zeros(num_envs, dtype=torch.bool), info

    # Wired as scripts/train.py wires it: the collector advances the reward statistics per step, and a
    # return_std config (the tuned ant SAC / TD3) refuses to normalize before a batch was counted.
    collector = LocalCollector(
        SyntheticEnv(), policy=algo.rollout_policy, buffer=buffer,
        rollout_horizon=buffer.T, num_envs=num_envs,
        seq_length=algo.seq_length, snapshot_stride=algo.stride,
        reward_normalizer=algo.reward_normalizer,
    )
    stream = iter(collector)
    # Two full fragments plus future context cover intake and delayed tails.
    span = algo.burn_in + algo.seq_length + algo.n_step + 1
    rounds = 2 + (span + buffer.T - 1) // buffer.T
    for _ in range(rounds):
        next(stream)

    logs = algo.update()
    assert "q_loss" in logs, f"no gradient step ran: {sorted(logs)}"
    for key, value in logs.items():
        assert math.isfinite(value), f"{key} went non-finite: {value}"


@pytest.mark.parametrize(
    "config_path",
    ALL_CONFIG_PATHS,
    ids=[f"{p.parent.name}/{p.stem}" for p in ALL_CONFIG_PATHS],
)
def test_every_shipped_config_names_a_bound_loss_type_the_loss_accepts(config_path: Path):
    """``bound_loss_type`` is checked only when ``bounds_loss_coef`` enables the loss: PPO
    registers ``BoundsLoss`` only when ``_wants_bounds_loss`` sees a positive coefficient and
    DAgger builds it only with ``bounds_loss_coef > 0.0``, so a disabled loss never reads the
    spelling and a misspelling would surface the day the coefficient is raised. Every config
    this repository ships spells a mode the loss accepts regardless of its coefficient; this
    gate globs only ``configs/`` here, not a dependent repository's recipes."""
    from dex_rl.algos.losses.policy import BoundsLoss
    from neural_blocks.utils.yaml_load import load_yaml
    algo_cfg = (load_yaml(config_path) or {})["algo_cfg"]
    if "bound_loss_type" in algo_cfg:
        assert algo_cfg["bound_loss_type"] in BoundsLoss.BOUND_LOSS_TYPES, config_path


def test_bounds_loss_refuses_a_misspelled_mode_instead_of_mapping_it():
    """A spelling outside BOUND_LOSS_TYPES is refused naming them: no alias quietly selects a
    penalty the recipe did not spell (a misspelling once fell through to the hinge; a recipe that
    wants the L2 penalty writes `regularisation`)."""
    from dex_rl.algos.losses.policy import BoundsLoss
    for spelling in ("regularization", "none"):
        with pytest.raises(ValueError, match="bound_loss_type must be one of"):
            BoundsLoss(name="bounds", weight=1.0, bound_loss_type=spelling)
    assert BoundsLoss(name="bounds", weight=1.0, bound_loss_type="regularisation").bound_loss_type == "regularisation"
