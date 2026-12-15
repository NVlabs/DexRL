"""Future auxiliary events, reset masking, and durable decision inputs."""

import pytest
import torch

from dex_rl.algos.losses import AuxLoss, AuxLossConfig
from dex_rl.buffers import SlotBuffer
from dex_rl.core.types import TensorSpec
from dex_rl.nn.blocks import MLPHeadBlock, MLPHeadConfig


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("reset_offset", [0, 1, 2, 3])
@pytest.mark.parametrize("truncated", [False, True])
def test_future_labels_exclude_resets_and_padding(
    chunk_size: int, reset_offset: int, truncated: bool
) -> None:
    from dex_rl.collectors.action_chunks import ActionChunkExecutor
    from dex_rl.core.rollout_policy import RolloutPolicy
    from dex_rl.models.policies.composed import ComposedPolicy
    from tests.fixtures import make_policy_cfg

    cfg = make_policy_cfg(3, 2)
    cfg["graph"]["action_head"]["action_chunk_size"] = chunk_size
    policy = RolloutPolicy(
        ComposedPolicy(cfg, num_envs=2),
        aux_target_shapes={
            "aux_position": (2,) if chunk_size == 1 else (chunk_size, 2),
            "aux_velocity": (1,) if chunk_size == 1 else (chunk_size, 1),
        },
    )

    class Env:
        def __init__(self) -> None:
            self.position = torch.zeros(2, 2)
            self.velocity = torch.zeros(2, 1)
            self.steps = 0

        def step(
            self, action: torch.Tensor
        ) -> tuple[
            dict[str, torch.Tensor],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            dict[str, dict[str, torch.Tensor]],
        ]:
            self.steps += 1
            self.position.fill_(self.steps)
            self.velocity.fill_(10 * self.steps)
            done = torch.tensor([self.steps == reset_offset + 1, False])
            if done[0]:
                self.position[0].fill_(999)
            zero = torch.zeros_like(done)
            return (
                {"obs": torch.zeros(2, 3)},
                torch.ones(2),
                zero if truncated else done,
                done if truncated else zero,
                {"aux_info": {"position": self.position, "velocity": self.velocity}},
            )

    env = Env()
    executor = ActionChunkExecutor(env, policy, lambda obs: (obs, None), discount=0.9)
    record = policy.act({"obs": torch.zeros(2, 3)})
    result = executor.execute(record, lambda step: None)
    valid = result.aux_targets["aux_valid_mask"]
    assert valid[1].all()
    expected_valid = torch.arange(chunk_size) < reset_offset
    assert torch.equal(valid[0], expected_valid[0] if chunk_size == 1 else expected_valid)
    position = result.aux_targets["aux_position"]
    velocity = result.aux_targets["aux_velocity"]
    if chunk_size == 1:
        position = position.unsqueeze(1)
        velocity = velocity.unsqueeze(1)
    torch.testing.assert_close(position[1, :, 0], torch.arange(1, chunk_size + 1).float())
    torch.testing.assert_close(velocity[1, :, 0], 10 * torch.arange(1, chunk_size + 1).float())
    if chunk_size == 1:
        assert not executor.scratch
        assert (
            result.aux_targets["aux_position"].untyped_storage().data_ptr()
            == env.position.untyped_storage().data_ptr()
        )


def test_legacy_auxiliary_head_keeps_checkpoint_and_rng() -> None:
    from tests.fixtures import make_policy_with_aux

    policy = make_policy_with_aux(3, 2)
    weights = {k: value.clone() for k, value in policy.state_dict().items()}
    rng = torch.get_rng_state().clone()
    policy.configure_auxiliary_predictions(("pred_object_pos",), 1)
    assert torch.equal(torch.get_rng_state(), rng)
    assert policy.predict_bus_specs["pred_object_pos"].shape == (3,)
    assert policy.state_dict().keys() == weights.keys()
    for key, value in policy.state_dict().items():
        assert torch.equal(value, weights[key])
    policy.load_state_dict(weights, strict=True)


@pytest.mark.parametrize("algorithm", ["ppo", "dagger"])
def test_empty_auxiliary_configuration_declares_no_mask(algorithm: str) -> None:
    from dex_rl.algos.dagger import DAgger
    from dex_rl.algos.ppo import PPO
    from tests.fixtures import make_policy

    cfg = {
        "num_envs": 2,
        "device": "cpu",
        "minibatch_size": 4,
        "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "actor_coef": 1.0,
    }
    policy = make_policy(3, 2)
    if algorithm == "ppo":
        cfg.pop("actor_coef")
        algo = PPO(policy, None, cfg, aux_spec=[], rollout_horizon=2)
    else:
        algo = DAgger(policy, None, cfg, aux_spec=[], has_teacher=False, rollout_horizon=2)
    assert "aux_valid_mask" not in {spec.name for spec in algo.tensor_specs("default")}


def test_full_covariance_flat_event_is_a_view_and_rejects_incompatible_strides() -> None:
    from dex_rl.models.policies.composed import ComposedPolicy
    from tests.fixtures import make_policy_cfg

    config = make_policy_cfg(3, 2, sigma_mode="predicted_full")
    config["graph"]["action_head"]["action_chunk_size"] = 3
    head = ComposedPolicy(config).action_head
    loc = torch.randn(4, 5, 3, 2)
    params = {"loc": loc, "scale_tril": torch.eye(6).expand(4, 5, 6, 6)}
    distribution = head.distribution_from_params(params)
    assert distribution.loc.untyped_storage().data_ptr() == loc.untyped_storage().data_ptr()
    params["loc"] = torch.randn(4, 5, 2, 3).transpose(-1, -2)
    with pytest.raises(RuntimeError, match="view"):
        head.distribution_from_params(params)


@pytest.mark.parametrize(
    "kwargs", [{}, {"output_dim": 3, "output_shape": (1, 3)}, {"output_shape": (0, 3)}]
)
def test_mlp_refuses_ambiguous_or_invalid_output(kwargs: dict[str, int | tuple[int, ...]]) -> None:
    with pytest.raises(ValueError, match="output"):
        MLPHeadBlock(
            MLPHeadConfig(
                input_dim=3,
                hidden_dims=[],
                activation="elu",
                inputs={"emb": "emb"},
                outputs={"prediction": "p"},
                **kwargs,
            )
        )


@pytest.mark.parametrize("algorithm", ["ppo", "dagger"])
@pytest.mark.parametrize("chunk_size", [1, 3])
def test_future_auxiliary_collection_and_update(algorithm: str, chunk_size: int) -> None:
    from dex_rl.algos.dagger import DAgger
    from dex_rl.algos.ppo import PPO
    from dex_rl.collectors.local import LocalCollector
    from dex_rl.models.policies.composed import ComposedPolicy
    from tests.fixtures import make_policy_cfg

    cfg = make_policy_cfg(3, 2, hidden_dims=[8])
    cfg["graph"]["action_head"]["action_chunk_size"] = chunk_size
    specs = []
    for key, dimension in (("position", 2), ("velocity", 1)):
        cfg["graph"][f"aux_{key}"] = {
            "type": "MLPHeadBlock",
            "inputs": {"emb": "emb"},
            "outputs": {"prediction": f"pred_{key}"},
            "input_dim": 8,
            "output_shape": [dimension] if chunk_size == 1 else [chunk_size, dimension],
            "hidden_dims": [],
            "activation": "elu",
        }
        specs.append(AuxLossConfig(f"pred_{key}", f"aux_{key}", normalize=True))
    policy = ComposedPolicy(cfg, num_envs=2)
    options = {
        "num_envs": 2,
        "device": "cpu",
        "minibatch_size": 4,
        "num_epochs": 1,
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
    }
    if algorithm == "ppo":
        algo = PPO(policy, None, options, aux_spec=specs, rollout_horizon=2 * chunk_size)
    else:
        options["actor_coef"] = 1.0
        algo = DAgger(
            policy, None, options, aux_spec=specs, has_teacher=False, rollout_horizon=2 * chunk_size
        )
    buffer = SlotBuffer(2, 2)
    algo.bind_buffer(buffer)

    class Env:
        def reset(self) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
            self.obs = torch.zeros(2, 3)
            self.tick = 0
            return {"obs": self.obs}, {}

        def step(
            self, action: torch.Tensor
        ) -> tuple[
            dict[str, torch.Tensor],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            dict[str, dict[str, torch.Tensor]],
        ]:
            self.tick += 1
            self.obs.fill_(self.tick)
            done = torch.tensor([self.tick == 1, False])
            return (
                {"obs": self.obs},
                torch.ones(2),
                done,
                torch.zeros_like(done),
                {"aux_info": {"position": self.obs[:, :2], "velocity": self.obs[:, :1]}},
            )

    before = policy.blocks["aux_position"].net[0].weight.detach().clone()
    next(
        iter(
            LocalCollector(
                Env(), algo.rollout_policy, buffer, 2 * chunk_size, num_envs=2, discount=algo.gamma
            )
        )
    )
    with buffer.acquire() as batch:
        expected_shape = (2, 2, 2) if chunk_size == 1 else (2, 2, chunk_size, 2)
        assert batch.data["aux_position"].shape == expected_shape
        assert not batch.data["aux_valid_mask"][0, 0].any()
        logs = algo.train_on(batch)
    assert torch.isfinite(torch.tensor(logs["pred_position"]))
    assert not torch.equal(before, policy.blocks["aux_position"].net[0].weight)


@pytest.mark.parametrize("leading", [(4,), (4, 5)])
@pytest.mark.parametrize("chunk_size", [1, 3])
def test_head_event_view_preserves_leading_axes(leading: tuple[int, ...], chunk_size: int) -> None:
    head = MLPHeadBlock(
        MLPHeadConfig(
            input_dim=7,
            output_shape=(chunk_size, 2),
            hidden_dims=[],
            activation="elu",
            inputs={"emb": "emb"},
            outputs={"prediction": "prediction"},
        )
    )
    emb = torch.randn(*leading, 7)
    prediction = head({"emb": emb})["prediction"]
    assert prediction.shape == (*leading, chunk_size, 2)
    flat = prediction.view(*leading, chunk_size * 2)
    assert flat.untyped_storage().data_ptr() == prediction.untyped_storage().data_ptr()
    torch.testing.assert_close(flat, head.net(emb))


@pytest.mark.parametrize(
    "loss_type, expected", [("l2", 3.0), ("mse", 10.0), ("l1", 3.0), ("huber", 2.5)]
)
def test_loss_averages_valid_predictions_and_excludes_empty_decisions(loss_type: str, expected: float) -> None:
    loss = AuxLoss(
        [AuxLossConfig("pred", "target", loss_type=loss_type)],
        mask_key="aux_valid_mask",
        name="aux",
    )
    pred = torch.tensor([[[2.0], [4.0], [float("nan")]], [[float("nan")]] * 3], requires_grad=True)
    target = torch.zeros_like(pred)
    valid = torch.tensor([[True, True, False], [False, False, False]])
    value, _ = loss.compute(pred=pred, target=target, aux_valid_mask=valid)
    torch.testing.assert_close(value, torch.tensor(expected))
    value.backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.count_nonzero(pred.grad[~valid]) == 0


def test_masked_normalization_ignores_nan_and_empty_batches() -> None:
    loss = AuxLoss(
        [AuxLossConfig("pred", "target", normalize=True)],
        mask_key="aux_valid_mask",
        name="aux",
    )
    target = torch.tensor([[[1.0], [3.0], [float("nan")]]])
    pred = torch.zeros_like(target, requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    value, _ = loss.compute(pred=pred, target=target, aux_valid_mask=valid)
    assert torch.isfinite(value)
    torch.testing.assert_close(loss._running_mean["pred"], torch.tensor([2.0]))
    torch.testing.assert_close(loss._running_var["pred"], torch.tensor([1.0]))
    count = loss._running_count["pred"].clone()
    empty, _ = loss.compute(pred=pred, target=target, aux_valid_mask=torch.zeros_like(valid))
    empty.backward()
    assert empty == 0 and torch.isfinite(pred.grad).all()
    torch.testing.assert_close(loss._running_count["pred"], count)
    torch.testing.assert_close(loss._running_mean["pred"], torch.tensor([2.0]))


@pytest.mark.parametrize("loss_type", ["l2", "mse", "l1", "huber"])
def test_normalized_loss_keeps_recurrent_time_separate(loss_type: str) -> None:
    loss = AuxLoss(
        [AuxLossConfig("pred", "target", normalize=True, loss_type=loss_type)],
        mask_key="aux_valid_mask",
        name="aux",
    )
    target = torch.randn(3, 2, 4, 5).transpose(0, 1)
    valid = torch.ones(3, 2, 4, dtype=torch.bool).transpose(0, 1)
    pred = torch.zeros_like(target, requires_grad=True)
    value, _ = loss.compute(pred=pred, target=target, aux_valid_mask=valid)
    assert torch.isfinite(value)
    value.backward()
    assert torch.isfinite(pred.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph regression")
def test_masked_auxiliary_stats_accumulate_during_cuda_graph_replay() -> None:
    loss = AuxLoss(
        [AuxLossConfig("pred", "target", normalize=True)],
        mask_key="aux_valid_mask",
        name="aux",
    )
    target = torch.tensor([[[1.0], [3.0]]], device="cuda")
    pred = torch.zeros_like(target, requires_grad=True)
    valid = torch.ones(1, 2, dtype=torch.bool, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            loss.compute(pred=pred, target=target, aux_valid_mask=valid)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        value, _ = loss.compute(pred=pred, target=target, aux_valid_mask=valid)
    count = loss._running_count["pred"].clone()
    graph.replay()
    graph.replay()
    torch.testing.assert_close(loss._running_count["pred"], count + 4)


def test_pre_step_copies_before_producer_mutation() -> None:
    buffer = SlotBuffer(1, 2)
    buffer.create_from_specs(
        [
            TensorSpec("obs", (3,)),
            TensorSpec("done", (), dtype="bool"),
            TensorSpec("action", (1, 2)),
            TensorSpec("reward", ()),
        ]
    )
    handle = buffer.begin_rollout(policy_version=0)
    obs = torch.ones(2, 3)
    done = torch.zeros(2, dtype=torch.bool)
    buffer.pre_step(handle, observations={"obs": obs}, dones=done)
    obs.fill_(9)
    done.fill_(True)
    buffer.post_step(handle, action=torch.zeros(2, 1, 2), reward=torch.zeros(2))
    buffer.end_rollout(handle)
    with buffer.acquire() as batch:
        assert torch.equal(batch.data["obs"], torch.ones(1, 2, 3))
        assert not batch.data["done"].any()


def test_complete_row_cannot_overwrite_an_unfinished_two_phase_row() -> None:
    buffer = SlotBuffer(1, 2)
    buffer.create_from_specs([TensorSpec("obs", (1,)), TensorSpec("reward", ())])
    handle = buffer.begin_rollout(policy_version=0)
    buffer.pre_step(handle, observations={"obs": torch.ones(2, 1)})
    with pytest.raises(RuntimeError, match="unfinished"):
        buffer.add_timestep(handle, obs=torch.zeros(2, 1), reward=torch.zeros(2))


@pytest.mark.parametrize("loss_type", ["l2", "mse", "l1", "huber"])
def test_singleton_normalized_loss_and_gradients_match_vector_contract(loss_type: str) -> None:
    torch.manual_seed(14)
    config = [AuxLossConfig("pred", "target", loss_type=loss_type, normalize=True)]
    legacy = AuxLoss(config, name="legacy")
    masked = AuxLoss(config, name="masked", mask_key="aux_valid_mask")
    for _ in range(3):
        target = torch.randn(3, 4, 5)
        prediction = torch.randn_like(target).requires_grad_()
        native = prediction.detach().clone().requires_grad_()
        reference, _ = legacy.compute(pred=prediction, target=target)
        actual, _ = masked.compute(
            pred=native,
            target=target,
            aux_valid_mask=torch.ones(3, 4, dtype=torch.bool),
        )
        reference.backward()
        actual.backward()
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(native.grad, prediction.grad)
