"""Collection metadata and distribution-independent chunk reduction contracts."""

from types import SimpleNamespace

import pytest
import torch

from dex_rl.core.algorithm import Algorithm
from dex_rl.utils.action_chunks import resolve_collection_geometry


def test_chunk_kl_does_not_require_gaussian_parameter_names() -> None:
    class Head:
        def kl_from_params(
            self,
            reference: dict[str, torch.Tensor],
            current: dict[str, torch.Tensor],
            valid: torch.Tensor,
        ) -> torch.Tensor:
            return ((reference["center"] - current["center"]).square() * valid).sum(-1)

    algo = SimpleNamespace(policy=SimpleNamespace(action_head=Head()))
    batch = {
        "center": torch.arange(12.0).reshape(2, 2, 3),
        "action_valid_mask": torch.tensor(
            [
                [[True, True, False], [True, False, False]],
                [[True, True, True], [False, False, False]],
            ]
        ),
    }
    snapshot = {"center": torch.zeros(4, 3, requires_grad=True)}
    result = Algorithm._compute_kl(algo, batch, torch.zeros(4), snapshot)
    expected = batch["center"].square().masked_fill(~batch["action_valid_mask"], 0).sum() / 4
    torch.testing.assert_close(result, expected)
    assert not result.requires_grad


@pytest.mark.parametrize(
    "chunk_size,horizon,seq_length,recurrent,expected",
    [
        (1, 16, 4, True, (1, 16, 4)),
        (4, 16, 8, True, (4, 4, 2)),
        (4, 16, 3, False, (4, 4, 1)),
        (1, 16, 1, False, (1, 16, 1)),
    ],
)
def test_resolve_control_geometry(
    chunk_size: int,
    horizon: int,
    seq_length: int,
    recurrent: bool,
    expected: tuple[int, int, int],
) -> None:
    policy = SimpleNamespace(
        action_head=SimpleNamespace(action_chunk_size=chunk_size), is_recurrent=recurrent
    )
    assert resolve_collection_geometry(policy, horizon, seq_length) == expected


@pytest.mark.parametrize(
    "horizon,seq_length,match",
    [
        (0, 8, "positive integer"),
        (True, 8, "positive integer"),
        (16.0, 8, "positive integer"),
        (15, 8, "action_chunk_size"),
        (16, 2, "must be >="),
        (16, 6, "divisible"),
        (12, 8, "decision_seq_length"),
        (16, 0, "positive integer"),
        (16, True, "positive integer"),
        (16, 8.0, "positive integer"),
    ],
)
def test_collection_geometry_rejects_partial_windows(
    horizon: int, seq_length: int, match: str
) -> None:
    policy = SimpleNamespace(action_head=SimpleNamespace(action_chunk_size=4), is_recurrent=True)
    with pytest.raises(ValueError, match=match):
        resolve_collection_geometry(policy, horizon, seq_length)


@pytest.mark.parametrize("algorithm", ["ppo", "dagger"])
@pytest.mark.parametrize("chunk_size,recurrent", [(1, False), (1, True), (4, False), (4, True)])
@pytest.mark.parametrize("auxiliary", [False, True])
def test_inference_and_learner_declare_same_collection_geometry(
    algorithm: str, chunk_size: int, recurrent: bool, auxiliary: bool
) -> None:
    from dex_rl.algos.registry import assemble_algorithm, assemble_rollout_policy
    from tests.fixtures import make_lstm_policy_cfg, make_policy_cfg

    cfg = make_lstm_policy_cfg(5, 3) if recurrent else make_policy_cfg(5, 3)
    cfg["graph"]["action_head"]["action_chunk_size"] = chunk_size
    if auxiliary:
        cfg["graph"]["aux"] = {
            "type": "MLPHeadBlock",
            "inputs": {"emb": "emb"},
            "outputs": {"prediction": "prediction"},
            "input_dim": cfg["graph"]["action_head"]["input_dim"],
            "output_shape": (3,) if chunk_size == 1 else (chunk_size, 3),
            "hidden_dims": [],
            "activation": "elu",
        }
    exp = SimpleNamespace(
        algorithm=algorithm,
        policy=cfg,
        critic=None,
        env_info=SimpleNamespace(critic_obs_dim=0, extras={}),
        device="cpu",
        num_envs=2,
        num_updates=1,
        rollout_horizon=16,
        teacher_ckpt=None,
        init_policy_ckpt=None,
        init_components=None,
        algo_cfg={
            "device": "cpu",
            "num_envs": 2,
            "seq_length": 8,
            "minibatch_size": 32,
            "num_epochs": 1,
            "actor_coef": 1.0,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        },
    )
    if auxiliary:
        exp.algo_cfg["aux_specs"] = [
            {
                "prediction_key": "prediction",
                "target_key": "aux_position",
                "loss_type": "mse",
                "loss_coef": 1.0,
            }
        ]
    # Build inference first: the learner must not supply omitted config defaults for it.
    rollout = assemble_rollout_policy(algorithm, exp=exp)
    learner = assemble_algorithm(algorithm, exp=exp, dist_ctx=None)
    try:
        assert rollout.aux_target_shapes == learner.rollout_policy.aux_target_shapes
        assert rollout.decision_horizon == learner.decision_horizon == 16 // chunk_size
        assert (
            rollout.decision_seq_length
            == learner.decision_seq_length
            == (8 // chunk_size if recurrent else 1)
        )
        assert (
            rollout.decision_snapshot_stride
            == learner.rollout_policy.decision_snapshot_stride
            == rollout.decision_seq_length
        )
        assert learner.rollout_policy.decision_horizon == rollout.decision_horizon
    finally:
        learner.close()


def test_off_policy_inference_keeps_overlapping_snapshot_stride() -> None:
    from dex_rl.algos.off_policy.assembly import assemble_off_policy_rollout_policy
    from tests.fixtures import make_lstm_policy_cfg

    policy_cfg = make_lstm_policy_cfg(5, 3)
    exp = SimpleNamespace(
        algo_cfg={"recurrent": {"seq_length": 6, "stride": 2}},
        policy=policy_cfg,
        q_critic=None,
        num_envs=2,
        device="cpu",
        rollout_horizon=8,
    )
    rollout = assemble_off_policy_rollout_policy(exp=exp)
    assert rollout.decision_horizon == 8
    assert rollout.decision_seq_length == 6
    assert rollout.decision_snapshot_stride == 2
    exp.rollout_horizon = 7
    with pytest.raises(ValueError, match="recurrent.stride=2"):
        assemble_off_policy_rollout_policy(exp=exp)


@pytest.mark.parametrize("partial_geometry", [False, True])
def test_registered_ppo_subclass_receives_core_geometry(
    monkeypatch: pytest.MonkeyPatch, partial_geometry: bool
) -> None:
    from dex_rl.algos import registry
    from dex_rl.algos.ppo import PPO
    from dex_rl.core.rollout_policy import RolloutPolicy
    from dex_rl.models.policies.composed import ComposedPolicy
    from tests.fixtures import make_lstm_policy_cfg

    class CustomPPO(PPO):
        pass

    def assemble_custom(*, exp: SimpleNamespace) -> RolloutPolicy:
        rollout = RolloutPolicy(ComposedPolicy(make_lstm_policy_cfg(5, 3), num_envs=2))
        if partial_geometry:
            rollout.decision_horizon = exp.rollout_horizon
        return rollout

    monkeypatch.setattr(registry, "ALGORITHMS", dict(registry.ALGORITHMS))
    registry.register_algorithm(
        "custom_ppo", cls=CustomPPO, assemble_rollout_policy=assemble_custom
    )
    exp = SimpleNamespace(rollout_horizon=12, algo_cfg={"seq_length": 4})
    if partial_geometry:
        with pytest.raises(ValueError, match="incomplete collection geometry"):
            registry.assemble_rollout_policy("custom_ppo", exp=exp)
        return
    rollout = registry.assemble_rollout_policy("custom_ppo", exp=exp)
    assert rollout.decision_horizon == 12
    assert rollout.decision_seq_length == rollout.decision_snapshot_stride == 4
    exp.rollout_horizon = 10
    with pytest.raises(ValueError, match="decision_seq_length=4"):
        registry.assemble_rollout_policy("custom_ppo", exp=exp)
