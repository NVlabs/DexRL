"""Regression: the actor-embedding bus key is derived from the head's routing,
not hardcoded to "emb". A config that routes the embedding to a differently
named bus key must still resolve (previously ``out.get("emb")`` silently
returned None and crashed later in analytical KL)."""
import torch

from dex_rl.models.policies.composed import ComposedPolicy
from fixtures import make_policy, make_policy_cfg


def _reroute_emb(cfg: dict, new_key: str) -> dict:
    """Point the encoder output + every head's emb input at ``new_key``."""
    g = cfg["graph"]
    g["encoder"]["outputs"]["embedding"] = new_key
    g["action_head"]["inputs"]["emb"] = new_key
    g["action_head"]["predict_inputs"]["emb"] = new_key
    g["value_head"]["inputs"]["emb"] = new_key
    return cfg


def test_default_emb_key_is_emb():
    policy = make_policy(obs_dim=4, action_dim=2)
    assert policy.action_emb_key == "emb"


def test_emb_key_follows_config_routing():
    cfg = _reroute_emb(make_policy_cfg(obs_dim=4, action_dim=2), "actor_latent")
    policy = ComposedPolicy(cfg, num_envs=1)
    assert policy.action_emb_key == "actor_latent"


def test_forward_output_indexable_by_emb_key():
    """The resolved key indexes the real embedding in the forward output —
    the exact lookup PPO.build_loss_context does for the analytical-KL snapshot."""
    cfg = _reroute_emb(make_policy_cfg(obs_dim=4, action_dim=2), "actor_latent")
    policy = ComposedPolicy(cfg, num_envs=1)
    out = policy({"obs": torch.randn(3, 4), "action": torch.randn(3, 2)})
    emb = out[policy.action_emb_key]
    assert emb.shape[0] == 3
    assert torch.isfinite(emb).all()
