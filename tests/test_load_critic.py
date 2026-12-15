"""``load_critic`` reads what ``checkpoint_state`` writes.

The code says ``critic``; the wire says ``priv_critic`` — the on-disk state key,
the IPC / sharing name in ``RolloutPolicy.networks()`` and the W&B key
``Loss/priv_critic`` — and the wire did not follow the code rename, so every
saved checkpoint and every loader in develop, downstream projects and dex_scale keeps working.
The public loader once read only a key nothing wrote; these pin the round trip
and the fail-loud path for a snapshot that predates the rename.
"""
from pathlib import Path

import pytest


def test_load_critic_reads_the_checkpoint_this_head_writes(tmp_path):
    """The code says ``critic``; the wire says ``priv_critic`` — on disk, in the
    IPC name and in the W&B key. The public loader must read what
    ``checkpoint_state`` writes (it once read only a key nothing wrote)."""
    import inspect
    import torch
    from dex_rl.algos.ppo import PPO
    from dex_rl.models.factory import load_critic
    from tests.fixtures import make_critic, make_critic_cfg, make_policy
    from dex_rl.buffers import SlotBuffer
    obs_dim, action_dim, critic_dim, num_envs = 4, 2, 6, 2
    cc = make_critic_cfg(critic_dim)
    cc.update({"minibatch_size": 8, "num_epochs": 1, "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
               "obs_specs": {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}}})
    params = inspect.signature(PPO).parameters
    ck = "critic" if "critic" in params else "asymmetric_critic"
    algo = PPO(make_policy(obs_dim, action_dim, hidden_dims=[8, 8]),
               SlotBuffer(horizon=4, slots_per_round=num_envs, device="cpu"),
               {"obs_shape": (obs_dim,), "critic_obs_shape": (critic_dim,), "action_shape": (action_dim,),
                "num_envs": num_envs, "device": "cpu", "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
                "minibatch_size": 8, "num_epochs": 1},
               **{ck: make_critic(critic_dim), ck + "_cfg": cc})
    state = algo.checkpoint_state()
    assert "priv_critic" in state and "priv_critic_optimizer" in state and "critic" not in state
    nn_dir = tmp_path / "run" / "nn"
    nn_dir.mkdir(parents=True)
    path = nn_dir / "last_1.pth"
    torch.save(state, path)
    net = load_critic(str(path), cc, critic_obs_dim=critic_dim, num_envs=num_envs, device="cpu")
    want = dict(algo.critic.graph.state_dict())
    got = dict(net.graph.state_dict()) if hasattr(net, "graph") else dict(net.state_dict())
    for k, v in want.items():
        assert k in got and torch.equal(got[k], v), k
    # a policy-only checkpoint names the key it lacks
    torch.save({"policy": {}}, nn_dir / "policy_only.pth")
    with pytest.raises(ValueError, match="no 'priv_critic' state"):
        load_critic(str(nn_dir / "policy_only.pth"), cc, critic_obs_dim=critic_dim, num_envs=num_envs, device="cpu")


def test_load_critic_names_a_pre_rename_snapshot_instead_of_guessing(tmp_path):
    import torch, yaml
    from dex_rl.models.factory import load_critic
    run = tmp_path / "run"
    (run / "nn").mkdir(parents=True)
    (run / "configs").mkdir()
    torch.save({"priv_critic": {}}, run / "nn" / "last_1.pth")
    (run / "configs" / "dex_rl_exp.yaml").write_text(yaml.safe_dump({"algorithm": "ppo", "privileged_critic": {"graph": {}}}))
    with pytest.raises(ValueError, match="predates the rename to 'critic'.*run_cfg\\['privileged_critic'\\]"):
        load_critic(str(run / "nn" / "last_1.pth"), None, critic_obs_dim=6, num_envs=2, device="cpu")


def test_load_critic_migrates_a_caller_supplied_snapshot(tmp_path):
    """A supplied ``pc_cfg`` is a saved snapshot like ``load_policy``'s: a pre-preset critic section
    (MLP encoder without ``interlayer_norm`` / ``first_activation``) builds and loads, and the
    caller's dict is left as it was."""
    import copy

    import torch

    from dex_rl.models.build import build_critic_from_config
    from dex_rl.models.factory import load_critic
    from tests.fixtures import make_critic_cfg
    critic_dim, num_envs = 6, 2
    cc = make_critic_cfg(critic_dim)
    cc["obs_specs"] = {"critic_obs": {"shape": [critic_dim], "dtype": "float32"}}
    graph = build_critic_from_config(copy.deepcopy(cc), critic_obs_dim=critic_dim, num_envs=num_envs, device="cpu")
    path = tmp_path / "critic.pth"
    torch.save(graph.state_dict(), path)

    legacy = copy.deepcopy(cc)
    stripped = 0
    for block in legacy["graph"].values():
        if isinstance(block, dict) and block.get("type") == "MLPEncoderBlock":
            for key in ("interlayer_norm", "first_activation"):
                block.pop(key, None)
                stripped += 1
    assert stripped >= 2, "fixture has no MLP encoder to strip"
    net = load_critic(str(path), legacy, critic_obs_dim=critic_dim, num_envs=num_envs, device="cpu")
    got = dict(net.graph.state_dict()) if hasattr(net, "graph") else dict(net.state_dict())
    for k, v in graph.state_dict().items():
        assert torch.equal(got[k], v), k
    assert all("interlayer_norm" not in b for b in legacy["graph"].values()
               if isinstance(b, dict) and b.get("type") == "MLPEncoderBlock")
