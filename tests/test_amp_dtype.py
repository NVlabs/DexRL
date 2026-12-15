"""``amp_dtype`` — which mixed precision ``amp`` selects, and who gets a scaler."""

import pytest
import torch

from dex_rl.utils.amp import AMP_DTYPES, needs_grad_scaler, resolve_amp_dtype
from dex_rl.utils.launch import build_train_parser


def test_the_default_reproduces_the_previous_fp16_behaviour():
    """``amp: true`` alone meant fp16 before this field existed, and still does —
    the field adds a choice without moving anyone already using AMP."""
    assert resolve_amp_dtype("fp16", enabled=True, where="algo_cfg") is torch.float16
    assert needs_grad_scaler(torch.float16)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("fp16", torch.float16),
        ("float16", torch.float16),
        ("bf16", torch.bfloat16),
        ("bfloat16", torch.bfloat16),
    ],
)
def test_amp_dtype_accepts_canonical_and_torch_aliases(name: str, expected: torch.dtype) -> None:
    assert resolve_amp_dtype(name, enabled=False, where="algo_cfg") is expected


def test_bf16_resolves_and_needs_no_scaler():
    """bf16 trades mantissa bits for fp32's exponent range, so gradients stay
    representable and the scaler — whose ``found_inf`` read synchronizes the
    host — is not built."""
    assert resolve_amp_dtype("bf16", enabled=False, where="algo_cfg") is torch.bfloat16
    assert not needs_grad_scaler(torch.bfloat16)


def test_an_unknown_dtype_raises_naming_the_config_path():
    with pytest.raises(ValueError, match=r"algo_cfg\.amp_dtype='fp8'"):
        resolve_amp_dtype("fp8", enabled=True, where="algo_cfg")


def test_the_error_lists_what_is_accepted():
    with pytest.raises(ValueError, match="float16"):
        resolve_amp_dtype("float32", enabled=False, where="algo_cfg")


def test_a_disabled_run_does_not_check_bf16_hardware_support(monkeypatch):
    """A config naming bf16 still loads where AMP is off, so a shared config can
    carry the setting onto a box that could not run it."""
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)

    assert resolve_amp_dtype("bf16", enabled=False, where="algo_cfg") is torch.bfloat16


def test_bf16_resolves_where_the_hardware_supports_it(monkeypatch):
    """The branch production actually takes: the call sites pass
    ``enabled=self.amp``, which is only True on CUDA, so every real bf16 run
    resolves through the hardware check rather than around it."""
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    assert resolve_amp_dtype("bf16", enabled=True, where="algo_cfg") is torch.bfloat16


def test_enabling_bf16_without_hardware_support_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)

    with pytest.raises(ValueError, match="does not support"):
        resolve_amp_dtype("bf16", enabled=True, where="algo_cfg")


def test_the_critic_checks_bf16_support_for_its_own_autocast(monkeypatch):
    """``critic.amp: true`` autocasts the critic step in ``algo_cfg.amp_dtype`` with the
    algorithm's own ``amp`` off, so the algorithm's resolve (``enabled=False``) never asked the
    hardware; the critic asks for its own switch. ``critic.amp: null`` inherits the algorithm's
    resolved decision and asks nothing more."""
    from dex_rl.models.critics.critic import Critic
    from tests.fixtures import make_critic, make_critic_cfg

    critic_dim = 5
    cfg = make_critic_cfg(critic_dim)
    cfg["normalize_input"] = False  # nothing of the critic's then moves to the device it names

    def critic(**over):
        return Critic(make_critic(critic_dim), {**cfg, **over}, device="cuda", amp=False,
                      amp_dtype=torch.bfloat16)

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    with pytest.raises(ValueError, match=r"critic\.amp .*does not support bfloat16"):
        critic(amp=True)
    assert critic().amp is False
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert critic(amp=True).amp is True


def test_every_declared_dtype_resolves():
    """The mapping is the single source for both the config Literal and the
    error message, so nothing can be listed and unresolvable."""
    for name in AMP_DTYPES:
        assert resolve_amp_dtype(name, enabled=False, where="algo_cfg") is AMP_DTYPES[name]


# ---------------------------------------------------------------------------
# The off-policy path — the one the fast references are
# ---------------------------------------------------------------------------

def test_off_policy_builds_no_scaler_for_bf16():
    """FastTD3, FastSAC and UniLab FlashSAC all run bf16 with no GradScaler.
    The reason is not precision: a scaler's ``unscale_`` reads ``found_inf`` on
    the host, which splits a compiled region and blocks CUDA-graph capture —
    UniLab's learner bails out of capture entirely when one exists. Both the
    actor's scaler and the critic's have to go for that to hold.
    """
    from fixtures import make_off_policy

    algo, _, _ = make_off_policy(6, 3, amp_dtype="bf16")

    # The dtype has to reach both optimizers' scalers: the actor's lives on the
    # algorithm, the critic's on QCritic, and either one left at fp16 would put
    # a host sync back in the step.
    assert algo.amp_dtype is torch.bfloat16
    assert algo.q_critic.amp_dtype is torch.bfloat16
    assert not needs_grad_scaler(algo.amp_dtype)
    assert not needs_grad_scaler(algo.q_critic.amp_dtype)
    # Asserting on `scaler.is_enabled()` would prove nothing here: these
    # fixtures build on CPU, where `amp` is False and every scaler is disabled
    # whatever the dtype. `needs_grad_scaler` is the half of that conjunction
    # the dtype actually decides.


def test_off_policy_defaults_to_fp16():
    """`amp: true` keeps meaning what it did before the field existed."""
    from fixtures import make_off_policy

    algo, _, _ = make_off_policy(6, 3)

    assert algo.amp_dtype is torch.float16
    assert algo.q_critic.amp_dtype is torch.float16
    assert needs_grad_scaler(algo.q_critic.amp_dtype)


def test_off_policy_rejects_an_unknown_dtype():
    from fixtures import make_off_policy

    with pytest.raises(ValueError, match="amp_dtype"):
        make_off_policy(6, 3, amp_dtype="fp8")


@pytest.mark.parametrize("name", AMP_DTYPES)
def test_train_cli_accepts_every_declared_dtype(name: str) -> None:
    args = build_train_parser().parse_args(["--amp_dtype", name])

    assert args.amp_dtype == name


@pytest.mark.parametrize("given", [None, "bf16"])
@pytest.mark.parametrize("algorithm", ["ppo", "off_policy"])
def test_the_config_keeps_the_dtype_s_NAME_not_the_dtype(algorithm, given):
    """`amp_dtype` is the one config field whose attribute is not of the declared
    type — the config names a dtype, the attribute holds one.

    That matters because the effective config is what `dex_rl_exp.yaml` records:
    PPO and DAgger fill their defaults into the caller's dict in place, and
    OffPolicy's `_backfill_resolved_cfg` copies every *unset* field back off the
    instance. Left absent, the latter wrote `torch.float16` into the config, and
    `save_metadata` then died on `yaml.dump` — after Isaac had come up, in every
    PPO and off-policy run, since no shipped config declares the field.
    """
    import fixtures
    import yaml

    build = fixtures.make_ppo if algorithm == "ppo" else fixtures.make_off_policy
    kwargs = {} if given is None else {"amp_dtype": given}
    algo, _, _ = build(6, 3, **kwargs)

    assert algo._cfg["amp_dtype"] == (given or "fp16")
    # The resolved dtype still has to be the runtime one.
    assert algo.amp_dtype is AMP_DTYPES[given or "fp16"]
    # And the config still has to survive the dump `save_metadata` performs.
    # safe_dump preserves shape tuples as sequences but rejects live dtype objects.
    assert "amp_dtype: " in yaml.safe_dump(algo._cfg)


def test_the_critic_runs_at_the_algorithms_amp_dtype():
    """The hoisted ``_init_critic`` once dropped ``amp_dtype`` and the
    Critic fell back to its fp16 default (plus a GradScaler) under
    ``amp_dtype: bf16`` — silently, since ``algo.amp_dtype`` still read bf16."""
    from dex_rl.algos.ppo import PPO
    from dex_rl.buffers import SlotBuffer
    from tests.fixtures import make_policy, make_critic
    obs_dim, action_dim, critic_dim, num_envs = 4, 2, 6, 2
    algo = PPO(
        make_policy(obs_dim, action_dim, hidden_dims=[8, 8]),
        SlotBuffer(horizon=4, slots_per_round=num_envs, device="cpu"),
        {"obs_shape": (obs_dim,), "critic_obs_shape": (critic_dim,), "action_shape": (action_dim,),
         "num_envs": num_envs, "device": "cpu", "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
         "minibatch_size": 8, "num_epochs": 1, "amp_dtype": "bf16"},
        critic=make_critic(critic_dim),
        critic_cfg={"normalize_input": True, "minibatch_size": 8, "num_epochs": 1,
                               "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
                               "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}}},
    )
    assert algo.amp_dtype is torch.bfloat16
    assert algo.critic.amp_dtype is algo.amp_dtype
