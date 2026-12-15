"""Rollout setup surface contract — guards the asymmetric-AC assembly path.

These exercise the exact production sequence the rollout worker runs at
startup (``attach_inference_normalizers`` → ``RolloutPolicy.networks`` →
``model_bytes``-style param walk → ``print_architecture``). That path had
no coverage, so when the ``ComposedPolicy`` / ``Critic`` has-a
refactor dropped wrapper methods the production code calls
(``set_obs_normalizer``, ``Policy.summary``, bare-module ``networks()``),
346 unit tests stayed green while every rollout crashed at setup.

Parametrized over feedforward + recurrent critics; both are real dextrah
topologies.
"""
import pytest
import torch

from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.models.critics.critic import Critic
from dex_rl.models.factory import attach_inference_normalizers
from dex_rl.utils.logger import print_architecture
from tests.fixtures import (
    make_critic,
    make_critic_cfg,
    make_lstm_critic,
    make_lstm_critic_cfg,
    make_lstm_policy,
    make_policy,
)

OBS_DIM, ACT_DIM, CRITIC_DIM = 10, 3, 12


def _build_rollout_policy(recurrent: bool):
    """Mirror assemble_ppo_rollout_policy: policy + wrapped critic."""
    if recurrent:
        policy = make_lstm_policy(OBS_DIM, ACT_DIM, num_envs=2)
        graph = make_lstm_critic(CRITIC_DIM, num_envs=2)
        pc_cfg = make_lstm_critic_cfg(CRITIC_DIM)
    else:
        policy = make_policy(OBS_DIM, ACT_DIM)
        graph = make_critic(CRITIC_DIM)
        pc_cfg = make_critic_cfg(CRITIC_DIM)
    pc_cfg["obs_specs"] = {"critic_obs": {"shape": [CRITIC_DIM], "dtype": "float32"}}
    pc_cfg["normalize_input"] = True
    critic = Critic(
        graph=graph, cfg=pc_cfg, device="cpu", num_envs=2,
    ).to("cpu").eval().requires_grad_(False)
    policy.eval()
    policy.requires_grad_(False)

    algo_cfg = {
        "normalization": {"obs": {"enabled": True, "clip": 5.0}, "value": {"enabled": True, "mode": "running", "clip": 5.0, "update_from": "values_and_returns"}, "advantage": {"enabled": True, "scope": "rollout"}},
        "obs_shape": [OBS_DIM],
    }
    # The line that crashed when set_obs_normalizer was missing.
    attach_inference_normalizers(
        policy, algo_cfg, "cpu",
        critic=critic, critic_cfg=pc_cfg,
        critic_obs_dim=CRITIC_DIM,
    )
    return RolloutPolicy(policy=policy, critic=critic)


@pytest.mark.parametrize("recurrent", [False, True])
def test_networks_are_bare_modules(recurrent):
    """Every value in networks() / networks_for_sharing() must be an
    nn.Module walkable by .parameters() — model_bytes + IPC require it."""
    rp = _build_rollout_policy(recurrent)
    for src in (rp.networks(), rp.networks_for_sharing()):
        for name, mod in src.items():
            assert isinstance(mod, torch.nn.Module), f"{name} is not an nn.Module"
            # The exact op model_bytes / the IPC publisher perform.
            list(mod.parameters())
            mod.state_dict()


@pytest.mark.parametrize("recurrent", [False, True])
def test_print_architecture_runs(recurrent):
    """print_architecture over the assembled policy + critic must not raise
    (needs Policy.summary() + critic .graph / .summary())."""
    rp = _build_rollout_policy(recurrent)
    text = print_architecture(
        rp.policy, critic=rp.critic,
        num_envs=2, obs_dim=OBS_DIM, act_dim=ACT_DIM, critic_obs_dim=CRITIC_DIM,
    )
    assert "Architecture" in text


@pytest.mark.parametrize("recurrent", [False, True])
def test_ipc_attach_contract(recurrent):
    """The shared nets must round-trip through the IPC attach op dex_scale's
    GPUPolicyManager runs: ``load_state_dict(sd, strict=True, assign=True)``.
    ``assign=True`` aliases params onto shared CUDA storage — overriding
    load_state_dict without forwarding it silently breaks IPC."""
    rp = _build_rollout_policy(recurrent)
    nets = {"model": rp.policy, **rp.networks_for_sharing()}
    for name, mod in nets.items():
        sd = mod.state_dict()
        # exact GPUPolicyManager._attach_to_shared_params call
        mod.load_state_dict(sd, strict=True, assign=True)
        for key, actual in mod.state_dict().items():
            assert actual.data_ptr() == sd[key].data_ptr(), (name, key)
            assert actual.stride() == sd[key].stride(), (name, key)


def test_load_state_dict_forwards_assign():
    """ComposedPolicy state_dict round-trips with assign=True (IPC attach)."""
    pol = make_lstm_policy(OBS_DIM, ACT_DIM, num_envs=2)
    make_lstm_policy(OBS_DIM, ACT_DIM, num_envs=2).load_state_dict(
        pol.state_dict(), strict=True, assign=True)


@pytest.mark.parametrize("recurrent", [False, True])
def test_inference_normalizer_attached(recurrent):
    """attach_inference_normalizers must leave a usable critic normalizer
    that estimate() consumes — the IPC alias destination."""
    rp = _build_rollout_policy(recurrent)
    assert rp.critic.obs_normalizer is not None
    assert any("_obs_norm_module" in k for k in rp.critic.graph.state_dict())
    val = rp.critic.estimate(torch.randn(2, CRITIC_DIM))
    assert val.shape == (2,)
