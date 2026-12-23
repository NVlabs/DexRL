import copy
from collections import Counter

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from dex_rl.algos.ppo import PPO
from dex_rl.algos.ppo.config import CriticConfig
from dex_rl.buffers import SlotBuffer
from dex_rl.models.build import build_critic_from_config
from dex_rl.models.critics.critic import Critic
from dex_rl.utils.optim import build_optimizer
from tests.fixtures import make_critic, make_critic_cfg, make_lstm_critic, make_policy
from tests.helpers import end_rollout, read, rollout_step, run_critic_update

# --- from test_ppo_critic_norm_clip.py ---


@pytest.mark.parametrize("radius", [None, 0.0, 0.2])
def test_critic_clipping_radius_is_independent_when_declared(radius: float | None) -> None:
    critic = Critic(
        make_critic(3),
        {
            "optimizer": {"type": "torch.optim.SGD", "lr": 0.0},
            "obs_specs": {"critic_obs": {"shape": [3], "dtype": "float32"}},
            "clip_value": True,
            "clip_eps": radius,
            "num_epochs": 1,
            "minibatch_size": 4,
        },
        device="cpu",
        clip_eps=0.1,
    )
    with torch.no_grad():
        for parameter in critic.graph.parameters():
            parameter.zero_()
        for module in critic.graph.modules():
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                module.bias.fill_(1.0)
    loss = run_critic_update(critic,
        flat_view={
            "critic_obs": torch.ones(4, 3),
            "value": torch.zeros(4),
            "return": torch.full((4,), 2.0),
        }
    )
    expected_radius = 0.1 if radius is None else radius
    assert critic.clip_eps == expected_radius
    assert loss == pytest.approx((2.0 - expected_radius) ** 2)


@pytest.mark.parametrize("radius", [-0.1, float("nan"), float("inf"), True, "0.2"])
def test_critic_rejects_invalid_clipping_radius(radius: float | bool | str) -> None:
    with pytest.raises(ValueError, match="critic.clip_eps"):
        CriticConfig.from_dict({"clip_eps": radius})


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_critic_requires_boolean_nonfinite_guard(value: int | str | None) -> None:
    with pytest.raises(ValueError, match="fail_on_nonfinite_grad"):
        CriticConfig.from_dict({"fail_on_nonfinite_grad": value})


def test_critic_nonfinite_gradient_guard_aborts_before_optimizer() -> None:
    critic = Critic(
        make_critic(3),
        {
            "optimizer": {"type": "torch.optim.Adam", "lr": 0.001},
            "obs_specs": {"critic_obs": {"shape": [3], "dtype": "float32"}},
            "fail_on_nonfinite_grad": True,
            "num_epochs": 1,
            "minibatch_size": 4,
        },
        device="cpu",
    )
    before = [parameter.detach().clone() for parameter in critic.graph.parameters()]
    handle = next(critic.graph.parameters()).register_hook(
        lambda gradient: torch.full_like(gradient, float("nan"))
    )
    try:
        with pytest.raises(RuntimeError, match="non-finite"):
            run_critic_update(critic,
                flat_view={
                    "critic_obs": torch.ones(4, 3),
                    "value": torch.zeros(4),
                    "return": torch.ones(4),
                }
            )
    finally:
        handle.remove()
    for parameter, expected in zip(critic.graph.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    assert critic.optimizer is not None and not critic.optimizer.state


def test_critic_clip_with_value_normalization_is_finite():
    torch.manual_seed(0)
    num_envs = 8
    horizon = 4
    obs_dim = 6
    critic_dim = 10
    action_dim = 3

    policy = make_policy(obs_dim, action_dim, hidden_dims=[32, 16])
    cv = make_critic(critic_dim)

    cfg = {
        "obs_shape": (obs_dim,),
        "critic_obs_shape": (critic_dim,),
        "action_shape": (action_dim,),
        "gamma": 0.99,
        "lam": 0.95,
        "minibatch_size": 16,
        "num_epochs": 2,
        "num_envs": num_envs,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "value_coef": 2.0,
        "normalization": {"value": {"enabled": True, "mode": "running", "clip": 5.0, "update_from": "values_and_returns"}, "advantage": {"enabled": True, "scope": "rollout"}},
        "clip_value": True,
    }
    cv_cfg = {
        "clip_value": True,
        "normalize_input": True,
        "minibatch_size": 16,
        "num_epochs": 2,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}},
    }
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    algo = PPO(policy, buffer, cfg, critic=cv, critic_cfg=cv_cfg)

    obs = {"obs": torch.randn(num_envs, obs_dim)}
    for _ in range(horizon):
        next_obs = {"obs": torch.randn(num_envs, obs_dim)}
        critic_obs = torch.randn(num_envs, critic_dim)
        rollout_step(algo, obs, torch.zeros(algo.num_envs),
                     torch.zeros(algo.num_envs, dtype=torch.bool),
                     critic_obs=critic_obs)
        obs = next_obs
    end_rollout(algo, obs, torch.randn(num_envs, critic_dim))
    logs = algo.update()

    assert "critic_loss" in logs
    assert torch.isfinite(torch.tensor(logs["critic_loss"]))
    assert algo.critic_obs_normalizer is not None


def test_critic_buffer_stores_raw_critic_obs():
    """Buffer must store raw critic_obs; CV normalizer is updated from buffer in update()."""
    torch.manual_seed(1)
    num_envs = 4
    obs_dim = 3
    critic_dim = 5
    action_dim = 2

    policy = make_policy(obs_dim, action_dim, hidden_dims=[8, 8])
    cv = make_critic(critic_dim)
    cfg = {
        "obs_shape": (obs_dim,),
        "critic_obs_shape": (critic_dim,),
        "action_shape": (action_dim,),
        "num_envs": num_envs,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "normalization": {"obs": {"clip": 5.0}},
    }
    cv_cfg = {"normalize_input": True, "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}}}
    buffer = SlotBuffer(horizon=1, slots_per_round=num_envs, device="cpu")
    algo = PPO(policy, buffer, cfg, critic=cv, critic_cfg=cv_cfg)

    obs = {"obs": torch.randn(num_envs, obs_dim)}
    huge_critic = torch.full((num_envs, critic_dim), 1e6)
    rollout_step(algo, obs, torch.zeros(num_envs), torch.zeros(num_envs, dtype=torch.bool), critic_obs=huge_critic)
    end_rollout(algo, obs, huge_critic)

    # Buffer stores raw critic_obs (normalization applied only when building batches in update())
    stored = read(algo.buffer)["critic_obs"][0]
    assert torch.allclose(stored, huge_critic), "buffer must store raw critic_obs"


# --- from test_ppo_critic_update_order.py ---


def test_critic_updates_before_policy_optimizer_step():
    torch.manual_seed(0)
    num_envs = 4
    horizon = 4
    obs_dim = 5
    critic_dim = 7
    action_dim = 2

    policy = make_policy(obs_dim, action_dim, hidden_dims=[16, 16])
    cv = make_critic(critic_dim)

    cfg = {
        "obs_shape": (obs_dim,),
        "critic_obs_shape": (critic_dim,),
        "action_shape": (action_dim,),
        "minibatch_size": 8,
        "num_epochs": 1,
        "num_envs": num_envs,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    cv_cfg = {
        "minibatch_size": 8,
        "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}},
    }
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    algo = PPO(policy, buffer, cfg, critic=cv, critic_cfg=cv_cfg)

    obs = {"obs": torch.randn(num_envs, obs_dim)}
    for _ in range(horizon):
        next_obs = {"obs": torch.randn(num_envs, obs_dim)}
        rollout_step(algo, obs, torch.zeros(num_envs), torch.zeros(num_envs, dtype=torch.bool), critic_obs=torch.randn(num_envs, critic_dim))
        obs = next_obs
    end_rollout(algo, obs, torch.randn(num_envs, critic_dim))

    events = []
    orig_cv_step = algo.critic.optimizer.step
    orig_step = algo.optimizer.step

    def wrapped_cv_step(*args, **kwargs):
        events.append("critic")
        return orig_cv_step(*args, **kwargs)

    def wrapped_step(*args, **kwargs):
        events.append("policy")
        return orig_step(*args, **kwargs)

    algo.critic.optimizer.step = wrapped_cv_step
    algo.optimizer.step = wrapped_step

    algo.update()

    assert events
    assert events[0] == "critic"


# --- from test_ppo_critic_zero_rnn_on_done.py ---


def test_critic_respects_zero_rnn_on_done_flag():
    """With ``zero_rnn_on_done=False`` the asymmetric critic must NOT zero its
    LSTM state when ``rollout_policy.reset(dones)`` is called."""
    num_envs = 2
    obs_dim = 4
    critic_dim = 5
    action_dim = 2

    policy = make_policy(obs_dim, action_dim, hidden_dims=[16])
    cv = make_lstm_critic(critic_dim, num_envs=num_envs, lstm_units=4)
    buf = SlotBuffer(horizon=2, slots_per_round=num_envs, device="cpu")
    cfg = {"obs_shape": (obs_dim,), "action_shape": (action_dim,),
           "critic_obs_shape": (critic_dim,),
           "num_envs": num_envs, "device": "cpu",
           "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}}
    cv_cfg = {"rnn": {"zero_rnn_on_done": False}, "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}}}
    algo = PPO(policy, buf, cfg, critic=cv, critic_cfg=cv_cfg)

    # Force the LSTM state to a non-zero baseline so we can detect zeroing.
    h, c = algo.critic.get_hidden_states()
    h.fill_(1.0)
    c.fill_(2.0)

    algo.rollout_policy.reset(torch.ones(num_envs))

    h_after, c_after = algo.critic.get_hidden_states()
    assert torch.all(h_after == 1.0), "h was zeroed despite zero_rnn_on_done=False"
    assert torch.all(c_after == 2.0), "c was zeroed despite zero_rnn_on_done=False"


# --- from test_ppo_recurrent_state.py ---


def test_compute_returns_keeps_recurrent_hidden_state():
    num_envs = 2
    obs_dim = 5
    action_dim = 3

    from tests.fixtures import make_lstm_policy
    policy = make_lstm_policy(
        obs_dim, action_dim,
        num_envs=num_envs, lstm_units=16, mlp_units=[8],
        layer_norm=True,
    )

    cfg = {
        "obs_shape": (obs_dim,),
        "action_shape": (action_dim,),
        "gamma": 0.99,
        "lam": 0.95,
        "minibatch_size": 2,
        "num_epochs": 1,
        "num_envs": num_envs,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    buffer = SlotBuffer(horizon=1, slots_per_round=num_envs, device="cpu")
    algo = PPO(policy, buffer, cfg)

    obs_t = {"obs": torch.randn(num_envs, obs_dim)}
    next_obs = {"obs": torch.randn(num_envs, obs_dim)}
    reward = torch.randn(num_envs)
    done = torch.zeros(num_envs, dtype=torch.bool)

    rollout_step(algo, obs_t, reward, done)

    h_before, c_before = policy.get_hidden_states()
    h_before = h_before.clone()
    c_before = c_before.clone()

    end_rollout(algo, next_obs)

    h_after, c_after = policy.get_hidden_states()
    assert torch.allclose(h_after, h_before), "actor hidden state changed in compute_returns"
    assert torch.allclose(c_after, c_before), "actor cell state changed in compute_returns"



# ---------------------------------------------------------------------------
# obs_clip bug fix — Critic line 82 used to ignore its obs_clip
# constructor parameter and hardcode 5.0.  This test pins the fix.
# ---------------------------------------------------------------------------


def test_critic_obs_specs_and_predict_bus_specs_populated():
    """Critic must populate obs_specs and predict_bus_specs when
    obs_specs is declared in pc_cfg, and the normalizer must be sized from
    obs_specs (not from a heuristic block introspection)."""
    obs_dim, critic_dim, action_dim = 6, 10, 3
    num_envs, horizon = 4, 4

    policy   = make_policy(obs_dim, action_dim, hidden_dims=[16])
    cv       = make_critic(critic_dim)
    buffer   = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")

    cfg = {
        "num_envs": num_envs,
        "device":   "cpu",
        "minibatch_size": 16,
        "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    cv_cfg = {
        "normalize_input": True,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4},
        "obs_specs": {
            "critic_obs": {"shape": [critic_dim], "dtype": "float32"},
        },
    }

    algo = PPO(policy, buffer, cfg, critic=cv, critic_cfg=cv_cfg)

    assert algo.critic is not None
    assert algo.critic.obs_specs, "critic.obs_specs must be non-empty"
    assert algo.critic_obs_normalizer is not None, (
        "Critic obs normalizer must be created when normalize_input=True "
        "and obs_specs is declared in pc_cfg."
    )
    # Verify the normalizer was sized correctly from obs_specs
    assert algo.critic_obs_normalizer.mean.shape == (critic_dim,)


def test_critic_obs_normalizer_honours_obs_clip():
    """``Critic(..., obs_clip=X)`` must set the obs normalizer's
    clip to X.  Regression test for a latent bug where the obs_clip kwarg
    was accepted but ignored at normalizer construction (hardcoded 5.0)."""
    from dex_rl.models.build import build_critic_from_config
    from dex_rl.models.critics.critic import Critic
    from tests.fixtures import make_critic_cfg

    critic_obs_dim = 8
    graph = build_critic_from_config(
        make_critic_cfg(critic_obs_dim), critic_obs_dim=critic_obs_dim,
        num_envs=1, device="cpu",
    )
    pc_cfg = {"normalize_input": True,
              "optimizer": {"type": "torch.optim.Adam", "lr": 3.0e-4}, "obs_specs": {"critic_obs": {"shape": [critic_obs_dim], "dtype": "float32"}}}
    pc = Critic(graph, pc_cfg, device="cpu", obs_clip=3.0)
    assert pc.obs_normalizer is not None
    assert pc.obs_normalizer.clip == 3.0


def test_critic_requires_explicit_optimizer():
    """A trainable Critic must declare an optimizer — no fabrication."""
    import pytest
    from fixtures import make_critic, make_critic_cfg

    from dex_rl.models.critics.critic import Critic
    critic_dim = 6
    graph = make_critic(critic_dim)
    cfg = make_critic_cfg(critic_dim)
    del cfg["optimizer"]                       # omit the now-required block
    with pytest.raises(ValueError, match="optimizer"):
        Critic(graph=graph, cfg=cfg, device="cpu", num_envs=1)


def test_privileged_critic_explained_variance_is_computed_once_per_update(monkeypatch):
    """The critic's explained variance is a once-per-update diagnostic from the last minibatch's step
    context (Critic.update_diagnostics), outside the recorded step: an update of several critic
    minibatches over several epochs computes it exactly once, and the metric is in the update's logs."""
    import dex_rl.models.critics.critic as critic_module
    from dex_rl.algos.losses import explained_variance
    torch.manual_seed(0)
    num_envs, horizon, obs_dim, critic_dim, action_dim = 4, 4, 3, 5, 2
    policy = make_policy(obs_dim, action_dim, hidden_dims=[8])
    cv = make_critic(critic_dim)
    cfg = {"obs_shape": (obs_dim,), "critic_obs_shape": (critic_dim,),
           "action_shape": (action_dim,), "num_envs": num_envs, "device": "cpu",
           "minibatch_size": num_envs * horizon, "num_epochs": 1,
           "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}}
    critic_minibatches, critic_epochs = 4, 2
    cv_cfg = {"minibatch_size": num_envs * horizon // critic_minibatches, "num_epochs": critic_epochs,
              "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
              "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}}}
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    algo = PPO(policy, buffer, cfg, critic=cv, critic_cfg=cv_cfg)
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    def counting_explained_variance(predictions, targets, *args, **kwargs):
        calls.append((predictions, targets))
        return explained_variance(predictions, targets, *args, **kwargs)
    monkeypatch.setattr(critic_module, "explained_variance", counting_explained_variance)
    step_calls: list[int] = []
    real_step = algo.critic.critic_opt_step
    def counting_step(batch):
        step_calls.append(1)
        return real_step(batch)
    algo.critic.critic_opt_step = counting_step
    for _ in range(horizon):
        rollout_step(algo, {"obs": torch.randn(num_envs, obs_dim)}, torch.randn(num_envs),
                     torch.zeros(num_envs, dtype=torch.bool), critic_obs=torch.randn(num_envs, critic_dim))
    end_rollout(algo, {"obs": torch.randn(num_envs, obs_dim)}, torch.randn(num_envs, critic_dim))
    logs = algo.update()
    assert len(step_calls) == critic_minibatches * critic_epochs                 # the step ran per minibatch
    assert len(calls) == 1                                                        # the diagnostic ran once
    ev = logs["privileged_critic_explained_variance"]
    assert torch.isfinite(torch.as_tensor(ev))
    assert float(ev) == pytest.approx(float(explained_variance(*calls[0])))


def test_critic_refuses_a_kl_adaptive_scheduler_at_construction():
    """Critic.finish_update steps per-update schedulers only; an AdaptiveLRScheduler takes the policy
    KL the critic never has, so declaring one would leave a schedule nothing runs."""
    cv = make_critic(5)
    cv_cfg = {
        "minibatch_size": 16, "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "lr_scheduler": {"type": "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler", "kl_threshold": 0.008},
        "obs_specs": {"critic_obs": {"shape": [5], "dtype": "float32"}},
    }
    cfg = {"obs_shape": (3,), "critic_obs_shape": (5,), "action_shape": (2,), "num_envs": 4, "device": "cpu",
           "minibatch_size": 16, "num_epochs": 1, "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}}
    buffer = SlotBuffer(horizon=4, slots_per_round=4, device="cpu")
    with pytest.raises(ValueError, match="AdaptiveLRScheduler.*nothing steps it"):
        PPO(make_policy(3, 2, hidden_dims=[8, 8]), buffer, cfg, critic=cv, critic_cfg=cv_cfg)


def test_a_recipe_declaring_the_kl_adaptive_critic_scheduler_launches_with_the_null_override(tmp_path, monkeypatch):
    """A launch recipe (the shape of ``configs/<task>/dex_rl_ppo_cfg.yaml``, reached through
    ``--config_path`` or the task's ``dex_rl_entry_point_cfg``) whose critic block declares the
    scheduler is launched with ``critic.lr_scheduler=null``: the section-prefixed override nulls
    the block's key through the native loader on both paths and the critic constructs at its
    constant optimizer lr. The refusal names the override and the launch recipe."""
    import sys

    import gymnasium as gym
    import yaml

    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

    recipe = {
        "algorithm": "ppo", "rollout_horizon": 4, "policy": {},
        "algo_cfg": {"minibatch_size": 16, "num_epochs": 1, "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}},
        "critic": {
            "minibatch_size": 16, "num_epochs": 1,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "lr_scheduler": {"type": "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler", "kl_threshold": 0.008},
            "obs_specs": {"critic_obs": {"shape": [5], "dtype": "float32"}},
        },
    }
    cfg = {"obs_shape": (3,), "critic_obs_shape": (5,), "action_shape": (2,), "num_envs": 4, "device": "cpu",
           **recipe["algo_cfg"]}

    def construct(critic_cfg):
        return PPO(make_policy(3, 2, hidden_dims=[8, 8]), SlotBuffer(horizon=4, slots_per_round=4, device="cpu"),
                   cfg, critic=make_critic(5), critic_cfg=critic_cfg)

    # --config_path: the recipe file itself
    path = tmp_path / "dex_rl_ppo_cfg.yaml"
    path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="launch recipe.*critic.lr_scheduler=null"):
        construct(load_dex_rl_cfg(config_path=str(path), algorithm="ppo")["critic"])
    overridden = load_dex_rl_cfg(config_path=str(path), algorithm="ppo", extra_args=["critic.lr_scheduler=null"])
    assert overridden["critic"]["lr_scheduler"] is None
    algo = construct(overridden["critic"])
    assert algo.critic.lr_scheduler is None and algo.critic.optimizer is not None

    # --task: the recipe resolved through the task's registered entry point ("package:file")
    package = tmp_path / "adaptive_critic_recipe"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "dex_rl_ppo_cfg.yaml").write_text(yaml.safe_dump(recipe))
    monkeypatch.syspath_prepend(str(tmp_path))
    task_id = "Dex-Test-Adaptive-Critic-Recipe-v0"
    gym.register(task_id, entry_point="unused:Env",
                 kwargs={"dex_rl_entry_point_cfg": "adaptive_critic_recipe:dex_rl_ppo_cfg.yaml"})
    try:
        with pytest.raises(ValueError, match="launch recipe.*critic.lr_scheduler=null"):
            construct(load_dex_rl_cfg(task_id, algorithm="ppo")["critic"])
        by_task = load_dex_rl_cfg(task_id, algorithm="ppo", extra_args=["critic.lr_scheduler=null"])
        assert by_task["critic"]["lr_scheduler"] is None
        assert construct(by_task["critic"]).critic.lr_scheduler is None
    finally:
        gym.registry.pop(task_id, None)
        sys.modules.pop("adaptive_critic_recipe", None)


def test_critic_minibatches_take_no_value_normalizer_and_the_algorithm_has_no_hook_for_one():
    """``Critic.prepare(batch, value_normalizer)`` is the one place the pooled value normalizer is
    applied; the minibatch schedule takes no normalizer and the algorithms carry no hook to pass
    one (a keyword no body reads is a seam without a consumer)."""
    import inspect

    from dex_rl.core.algorithm import Algorithm
    for schedule in (Critic.minibatch_plan, Critic.gather_minibatch):
        assert "value_normalizer" not in inspect.signature(schedule).parameters
    assert not hasattr(Algorithm, "_critic_minibatch_kwargs") and not hasattr(PPO, "_critic_minibatch_kwargs")
    assert "value_normalizer" in inspect.signature(Critic.prepare).parameters


def test_unweighted_unclipped_value_regression_is_the_fused_mean_squared_error(monkeypatch) -> None:
    """The default critic path (no task weighting, no value clipping) regresses through one
    ``F.mse_loss`` per minibatch, the op PPO without a task block has always issued; the clipped
    path keeps the per-sample form the clip needs and never calls it. Both agree on the value."""
    import torch.nn.functional as functional
    calls: list[int] = []
    fused = functional.mse_loss

    def counted(*args, **kwargs):
        calls.append(1)
        return fused(*args, **kwargs)

    monkeypatch.setattr(functional, "mse_loss", counted)

    def build(clip_value: bool) -> Critic:
        critic = Critic(
            make_critic(3),
            {
                "optimizer": {"type": "torch.optim.SGD", "lr": 0.0},
                "obs_specs": {"critic_obs": {"shape": [3], "dtype": "float32"}},
                "clip_value": clip_value,
                "clip_eps": 0.1,
                "num_epochs": 1,
                "minibatch_size": 4,
            },
            device="cpu",
        )
        with torch.no_grad():
            for parameter in critic.graph.parameters():
                parameter.zero_()
            for module in critic.graph.modules():
                if isinstance(module, torch.nn.Linear) and module.bias is not None:
                    module.bias.fill_(1.0)
        return critic

    view = {"critic_obs": torch.ones(4, 3), "value": torch.zeros(4), "return": torch.full((4,), 2.0)}
    loss = run_critic_update(build(clip_value=False), flat_view=dict(view))
    assert loss == pytest.approx(1.0)
    assert len(calls) == 1, "one fused mean squared error per minibatch on the default path"
    loss_clipped = run_critic_update(build(clip_value=True), flat_view=dict(view))
    assert loss_clipped == pytest.approx((2.0 - 0.1) ** 2)
    assert len(calls) == 1, "the clipped path keeps its per-sample form"




def test_a_view_without_the_critic_input_is_a_fault_not_a_skip():
    """Every rank binds the same config over equal shards, so a view that lacks the critic
    input, or has no rows, is an error on this rank rather than a skip its peers could not follow."""
    critic = Critic(
        make_critic(3),
        {
            "optimizer": {"type": "torch.optim.SGD", "lr": 0.0},
            "obs_specs": {"critic_obs": {"shape": [3], "dtype": "float32"}},
            "num_epochs": 1,
            "minibatch_size": 4,
        },
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="lacks .* or has no rows"):
        next(iter(critic.minibatch_plan({"return": torch.zeros(8)}, 1)))
    empty = {"critic_obs": torch.zeros(0, 3), "return": torch.zeros(0)}
    with pytest.raises(RuntimeError, match="lacks .* or has no rows"):
        next(iter(critic.minibatch_plan(empty, 1)))


# --- the default critic step against a frozen copy of its inline math ---
# An ordinary policy and an asymmetric critic under pooled value normalization, one critic
# minibatch per update: the update is one optimizer step, held to independently written math
# (target normalization, the fused mean squared error, the clip, the explained variance) and to
# the exact op list the step issues.

_N, _T = 8, 4
_OBS_DIM, _ACTION_DIM, _CRITIC_DIM = 6, 2, 7
_MAX_GRAD_NORM = 0.5


def _plain_ppo() -> tuple[PPO, dict]:
    critic_cfg = make_critic_cfg(_CRITIC_DIM, hidden_dims=[16])
    critic_cfg.update(clip_value=False, normalize_input=True, minibatch_size=_N * _T, num_epochs=1)
    graph = build_critic_from_config(critic_cfg, critic_obs_dim=_CRITIC_DIM, num_envs=_N, device="cpu")
    cfg = {
        "action_shape": (_ACTION_DIM,),
        "obs_shape": (_OBS_DIM,),
        "critic_obs_shape": (_CRITIC_DIM,),
        "gamma": 0.99,
        "lam": 0.95,
        "minibatch_size": 16,
        "num_epochs": 1,
        "num_envs": _N,
        "device": "cpu",
        "clip_eps": 0.2,
        "max_grad_norm": _MAX_GRAD_NORM,
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-2},
        "normalization": {
            "advantage": {"enabled": True, "scope": "rollout"},
            "value": {"enabled": True, "mode": "running", "clip": 5.0, "update_from": "values_and_returns"},
        },
    }
    algo = PPO(
        make_policy(_OBS_DIM, _ACTION_DIM, hidden_dims=[16, 16]),
        SlotBuffer(horizon=_T, slots_per_round=_N, device="cpu"),
        cfg,
        critic=graph,
        critic_cfg=critic_cfg,
    )
    return algo, critic_cfg


def _fill_plain(algo: PPO, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    for _ in range(_T):
        rollout_step(
            algo,
            {"obs": torch.randn(_N, _OBS_DIM, generator=g)},
            torch.randn(_N, generator=g),
            torch.zeros(_N, dtype=torch.bool),
            critic_obs=torch.randn(_N, _CRITIC_DIM, generator=g),
        )
    end_rollout(algo, {"obs": torch.randn(_N, _OBS_DIM, generator=g)}, torch.randn(_N, _CRITIC_DIM, generator=g))


def _detached(batch: dict) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in batch.items() if isinstance(v, torch.Tensor)}


def test_one_update_equals_the_frozen_inline_critic_math():
    """One ``PPO.update()`` against the frozen math run from the same pre-step state on the same
    minibatch, plus one optimizer step of the same configuration on a copy of the critic: the
    prepared targets, every logged critic metric (keys and values) and the whole post-step state
    are equal bit for bit."""
    torch.manual_seed(0)
    algo, critic_cfg = _plain_ppo()
    critic = algo.critic
    reference = copy.deepcopy(critic.graph)  # the architecture; its state is the pre-step snapshot
    steps: list[tuple[dict, dict, dict, dict, dict]] = []
    raw_by_prepared: dict[int, dict] = {}
    prepare, step = critic.prepare, critic.critic_opt_step

    def spy_prepare(batch, value_normalizer):
        out = prepare(batch, value_normalizer)
        raw_by_prepared[id(out)] = _detached(batch)
        return out

    def spy_step(batch):
        before = (
            raw_by_prepared[id(batch)],
            _detached(batch),
            {k: v.detach().clone() for k, v in critic.graph.state_dict().items()},
            copy.deepcopy(critic.optimizer.state_dict()),
        )
        metrics, ctx = step(batch)
        steps.append((*before, _detached(ctx)))
        return metrics, ctx

    critic.prepare, critic.critic_opt_step = spy_prepare, spy_step
    _fill_plain(algo, seed=1)
    logs = algo.update()

    assert len(steps) == 1, "one minibatch, one epoch: one optimizer step per update"
    raw, prepared, graph_state, optimizer_state, step_ctx = steps[0]
    assert prepared["critic_obs"].shape[0] == _N * _T
    reference.load_state_dict(graph_state)
    # the learner hands the critic its pre-normalized targets; the pooled normalizer made them
    assert torch.equal(
        raw["_norm_return"], algo.value_normalizer.normalize(raw["return"].unsqueeze(-1)).squeeze(-1)
    )
    returns = raw["_norm_return"]
    assert torch.equal(step_ctx["returns"], returns)

    optimizer = build_optimizer(reference.parameters(), critic_cfg["optimizer"])
    optimizer.load_state_dict(optimizer_state)
    value = reference({"critic_obs": prepared["critic_obs"].float()})["value"].reshape(-1)
    loss = F.mse_loss(value, returns)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(list(reference.parameters()), _MAX_GRAD_NORM)
    optimizer.step()
    predictions, targets = value.detach().float(), returns.float()
    var_t = targets.var(unbiased=False)
    explained = torch.where(
        var_t < 1e-8, torch.zeros_like(var_t), 1.0 - (targets - predictions).var(unbiased=False) / var_t.clamp(min=1e-8)
    )
    expected = {
        "critic_loss": loss.detach(),
        "privileged_critic_value_loss": loss.detach(),
        "critic_grad_norm": norm,
        "critic_grad_skipped": torch.zeros(()),
        "privileged_critic_explained_variance": explained,
    }

    logged = {k for k in logs if k.startswith(("critic_", "privileged_critic_"))}
    extra, missing = sorted(logged - set(expected)), sorted(set(expected) - logged)
    mismatched = {
        key: (logs[key], float(expected[key]))
        for key in sorted(set(expected) & logged)
        if logs[key] != float(expected[key])
    }
    after = critic.graph.state_dict()
    assert set(after) == set(reference.state_dict())
    state_diff = {
        key: float((after[key].double() - value.double()).abs().max())
        for key, value in reference.state_dict().items()
        if not torch.equal(after[key], value)
    }
    # one assertion, so a failure names every difference at once
    assert not extra and not missing and not mismatched and not state_diff, (
        f"extra logged keys: {extra}; missing logged keys: {missing}; "
        f"logged != reference (key: logged, reference): {mismatched}; "
        f"post-step state != reference (key: max abs): {state_diff}"
    )


class _CountOps(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops: Counter[str] = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[str(func.overloadpacket)] += 1
        return func(*args, **(kwargs or {}))


# every op the dispatcher sees in one default critic step (forward, loss, backward, clip,
# optimizer step, grad metrics): the fused mean squared error and no per-minibatch variance
PLAIN_CRITIC_STEP_OPS: dict[str, int] = {
    "aten._foreach_mul_": 1,
    "aten._foreach_norm": 1,
    "aten._local_scalar_dense": 5,
    "aten._to_copy": 1,
    "aten.abs": 2,
    "aten.add": 1,
    "aten.add_": 8,
    "aten.addcdiv_": 4,
    "aten.addcmul_": 4,
    "aten.addmm": 2,
    "aten.bitwise_not": 1,
    "aten.clamp": 1,
    "aten.detach": 8,
    "aten.div": 4,
    "aten.elu": 1,
    "aten.elu_backward": 1,
    "aten.eq": 2,
    "aten.lerp_": 4,
    "aten.lift_fresh": 4,
    "aten.linalg_vector_norm": 1,
    "aten.mm": 3,
    "aten.mse_loss": 1,
    "aten.mse_loss_backward": 1,
    "aten.mul": 3,
    "aten.mul_": 4,
    "aten.ne": 2,
    "aten.new_zeros": 1,
    "aten.ones_like": 1,
    "aten.reciprocal": 1,
    "aten.sqrt": 4,
    "aten.squeeze": 1,
    "aten.stack": 1,
    "aten.sum": 2,
    "aten.t": 9,
    "aten.unsqueeze": 1,
    "aten.view": 4,
    "aten.where": 1,
    "aten.zeros_like": 8,
    "profiler._record_function_enter_new": 2,
    "profiler._record_function_exit": 2,
}


def test_the_default_critic_step_issues_todays_ops_exactly():
    """The plain critic's optimizer step is one fused mean squared error per minibatch with no
    per-minibatch variance, and every op it issues is the one recorded here."""
    torch.manual_seed(0)
    algo, _ = _plain_ppo()
    critic = algo.critic
    step = critic.critic_opt_step
    counted: list[Counter[str]] = []

    def spy_step(batch):
        with _CountOps() as count:
            result = step(batch)
        counted.append(count.ops)
        return result

    critic.critic_opt_step = spy_step
    _fill_plain(algo, seed=1)
    algo.update()
    assert len(counted) == 1
    ops = counted[0]
    assert ops["aten.mse_loss"] == 1 and ops["aten.var"] == 0, dict(ops)
    assert dict(ops) == PLAIN_CRITIC_STEP_OPS, {
        k: (ops[k], PLAIN_CRITIC_STEP_OPS.get(k, 0))
        for k in sorted(set(ops) | set(PLAIN_CRITIC_STEP_OPS))
        if ops[k] != PLAIN_CRITIC_STEP_OPS.get(k, 0)
    }
