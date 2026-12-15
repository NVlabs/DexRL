"""Test MLPHeadBlock + AuxLoss integration with PPO."""
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.nn.blocks import MLPHeadBlock, MLPHeadConfig
from tests.fixtures import make_policy
from tests.helpers import end_rollout, rollout_step


def _make_policy_with_aux(obs_dim, action_dim, hidden_dims=None):
    """Build a policy graph with an MLPHeadBlock head."""
    hidden_dims = hidden_dims or [32]
    emb_dim = hidden_dims[-1]
    return make_policy(obs_dim, action_dim, hidden_dims=hidden_dims, aux_output_dim=3)


def _algo_cfg(obs_dim, action_dim, num_envs, aux_pred_key="pred_object_pos",
              aux_target_key="aux_object_pos"):
    return {
        "obs_shape":   (obs_dim,),
        "action_shape": (action_dim,),
        "num_envs":    num_envs,
        "device":      "cpu",
        "minibatch_size":  8,
        "num_epochs":  1,
        "optimizer":   {"type": "torch.optim.Adam", "lr": 3e-4},
        "aux_specs": [{"prediction_key": aux_pred_key,
                       "target_key": aux_target_key,
                       "loss_type": "l2", "loss_coef": 10.0, "normalize": False}],
    }


def test_aux_prediction_block_output_shape():
    cfg = MLPHeadConfig(
        inputs={"emb": "emb"},
        outputs={"prediction": "pred_pos"},
        input_dim=32, output_dim=3,
        hidden_dims=[], activation="elu",
    )
    block = MLPHeadBlock(cfg)
    emb = torch.randn(4, 32)
    out = block.forward({"emb": emb})
    assert out["pred_pos"].shape == (4, 3)


def test_aux_prediction_block_seq_mode():
    cfg = MLPHeadConfig(
        inputs={"emb": "emb"},
        outputs={"prediction": "pred_pos"},
        input_dim=32, output_dim=3,
        hidden_dims=[], activation="elu",
    )
    block = MLPHeadBlock(cfg)
    emb = torch.randn(4, 5, 32)  # (B, T, D)
    out = block.forward({"emb": emb})
    assert out["pred_pos"].shape == (4, 5, 3)


def test_aux_prediction_block_registered():
    from neural_blocks import build_block_from_dict
    block = build_block_from_dict({
        "type": "MLPHeadBlock",
        "inputs": {"emb": "emb"},
        "outputs": {"prediction": "pred_pos"},
        "input_dim": 16, "output_dim": 3,
        "hidden_dims": [], "activation": "elu",
    })
    assert isinstance(block, MLPHeadBlock)


def test_ppo_registers_aux_loss():
    """AuxLoss should appear in the loss registry."""
    from tests.fixtures import make_policy_with_aux
    obs_dim, action_dim, num_envs = 5, 2, 4
    policy = make_policy_with_aux(obs_dim, action_dim)
    buffer = SlotBuffer(horizon=4, slots_per_round=num_envs, device="cpu")
    cfg = _algo_cfg(obs_dim, action_dim, num_envs)
    from dex_rl.algos.losses import AuxLossConfig
    _raw = cfg.pop("aux_specs", None)
    aux_specs = [AuxLossConfig(**e) for e in _raw] if _raw else None
    algo = PPO(policy, buffer, cfg, aux_spec=aux_specs)
    loss_names = list(algo.losses._losses.keys())
    assert any("aux_" in n for n in loss_names), f"No aux loss in {loss_names}"


def test_ppo_aux_full_pipeline():
    """Run rollout + update with MLPHeadBlock end-to-end."""
    from tests.fixtures import make_policy_with_aux
    obs_dim, action_dim, num_envs, horizon = 5, 2, 4, 4
    policy = make_policy_with_aux(obs_dim, action_dim)
    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    cfg = _algo_cfg(obs_dim, action_dim, num_envs)
    from dex_rl.algos.losses import AuxLossConfig
    _raw = cfg.pop("aux_specs", None)
    aux_specs = [AuxLossConfig(**e) for e in _raw] if _raw else None
    algo = PPO(policy, buffer, cfg, aux_spec=aux_specs)

    obs = {"obs": torch.randn(num_envs, obs_dim)}
    for _ in range(horizon):
        info = {"aux_info": {"object_pos": torch.randn(num_envs, 3)}}
        rollout_step(algo, obs, torch.zeros(num_envs),
                     torch.zeros(num_envs, dtype=torch.bool), info=info)
    end_rollout(algo, obs)

    logs = algo.update()
    assert "policy_loss" in logs
    # The per-prediction loss reaches the log dict under its prediction key.
    # It used to be computed every step and thrown away: ``AuxLoss.compute``
    # discarded the details ``compute_losses`` returned, and nothing else in the
    # workspace called that method.
    assert logs["pred_object_pos"] > 0.0


def test_ppo_aux_weights_update():
    """MLPHeadBlock weights must change after an update."""
    from tests.fixtures import make_policy_with_aux
    obs_dim, action_dim, num_envs, horizon = 5, 2, 4, 4
    policy = make_policy_with_aux(obs_dim, action_dim)

    # Find the MLPHeadBlock in the graph
    aux_block = next(b for b in policy.blocks.values() if isinstance(b, MLPHeadBlock))
    w_before = next(aux_block.parameters()).clone()

    buffer = SlotBuffer(horizon=horizon, slots_per_round=num_envs, device="cpu")
    cfg = _algo_cfg(obs_dim, action_dim, num_envs)
    from dex_rl.algos.losses import AuxLossConfig
    _raw = cfg.pop("aux_specs", None)
    aux_specs = [AuxLossConfig(**e) for e in _raw] if _raw else None
    algo = PPO(policy, buffer, cfg, aux_spec=aux_specs)

    obs = {"obs": torch.randn(num_envs, obs_dim)}
    for _ in range(horizon):
        info = {"aux_info": {"object_pos": torch.randn(num_envs, 3)}}
        rollout_step(algo, obs, torch.zeros(num_envs),
                     torch.zeros(num_envs, dtype=torch.bool), info=info)
    end_rollout(algo, obs)
    algo.update()

    w_after = next(aux_block.parameters())
    assert not torch.equal(w_before, w_after), "MLPHeadBlock weights must update"
