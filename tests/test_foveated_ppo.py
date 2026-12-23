"""Tests for the motor/gaze action head, the gaze cloning loss and the rollout recording."""

import json
from pathlib import Path

import pytest
import torch

from dex_rl.algos.foveated_ppo.algo import (
    FOVEATED_PPO,
    GAZE_TEACHER_ACTION_KEY,
    GAZE_TEACHER_VALID_KEY,
    FoveatedPPO,
    GazeBCLoss,
    GazeTeacherRolloutPolicy,
    assemble_foveated_rollout_policy,
    executed_gaze_params,
)
from dex_rl.algos.registry import ALGORITHMS, get_algorithm_class, get_algorithm_config_family
from dex_rl.buffers import SlotBuffer
from dex_rl.core.types import is_rnn_state_key
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.nn.blocks.action_heads import MotorGazeGaussianActionHeadBlock
from dex_rl.nn.text.instruction_table import (
    INSTRUCTION_CODE_BITS,
    VOCABULARY_DIGEST_KEY,
    vocabulary_digest,
)
from dex_rl.utils.distributed import DistributedContext
from neural_blocks import build_block_from_dict
from neural_blocks.utils.yaml_load import load_yaml

EMB_DIM, ACTION_DIM, MOTOR_DIM = 16, 7, 5


def _head(**overrides: object) -> MotorGazeGaussianActionHeadBlock:
    return build_block_from_dict(_head_fields(**overrides))


def _head_fields(**overrides: object) -> dict[str, object]:
    fields = {
        "type": "MotorGazeGaussianActionHeadBlock",
        "input_dim": EMB_DIM,
        "action_dim": ACTION_DIM,
        "gaze_action_dim": ACTION_DIM - MOTOR_DIM,
        "log_std_init": 0.0,
        "mean_activation": "none",
        "sigma_mode": "free",
        "log_std_bounds": [-11.0, 0.5],
        "sampling_mode": "icdf",
        "inputs": {"emb": "emb", "action": "action"},
        "outputs": {"loc": "loc", "scale": "scale", "log_prob": "log_prob", "entropy": "entropy"},
        "predict_inputs": {"emb": "emb"},
        "predict_outputs": {
            "loc": "loc",
            "scale": "scale",
            "action": "action",
            "log_prob": "log_prob",
            "entropy": "entropy",
        },
    }
    return {**fields, **overrides}


def test_head_scores_only_the_motor_dims() -> None:
    torch.manual_seed(0)
    head = _head()
    with torch.no_grad():
        head.log_std.uniform_(-1.0, 0.0)
    emb = torch.randn(32, EMB_DIM)

    sampled = head.predict({"emb": emb})
    action, loc, scale = sampled["action"], sampled["loc"], sampled["scale"]
    scored = head({"emb": emb, "action": action})

    assert action.shape == (32, ACTION_DIM)
    motor = torch.distributions.Normal(loc[:, :MOTOR_DIM], scale[:, :MOTOR_DIM])
    expected = motor.log_prob(action[:, :MOTOR_DIM]).sum(dim=-1)
    # The same likelihood at sampling and at scoring: the motor dims' alone.
    torch.testing.assert_close(sampled["log_prob"], expected)
    torch.testing.assert_close(scored["log_prob"], expected)
    torch.testing.assert_close(scored["entropy"], motor.entropy().sum(dim=-1))
    # Moving the gaze part of the action changes no likelihood.
    moved = action.clone()
    moved[:, MOTOR_DIM:] += 3.0
    torch.testing.assert_close(head({"emb": emb, "action": moved})["log_prob"], expected)


def test_preset_builds_the_head_once_its_wiring_is_set(tmp_path: Path) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        f"""
_include: dexrl:blocks/action_heads/motor_gaze_gaussian.yaml
input_dim: {EMB_DIM}
action_dim: {ACTION_DIM}
gaze_action_dim: {ACTION_DIM - MOTOR_DIM}
inputs: {{emb: emb, action: action}}
outputs: {{loc: loc, scale: scale, log_prob: log_prob, entropy: entropy}}
"""
    )

    head = build_block_from_dict(load_yaml(str(recipe)))

    assert isinstance(head, MotorGazeGaussianActionHeadBlock)
    assert head.cfg.gaze_action_dim == ACTION_DIM - MOTOR_DIM


def test_head_kl_ignores_the_gaze() -> None:
    head = _head()
    reference = {"loc": torch.zeros(4, ACTION_DIM), "scale": torch.ones(4, ACTION_DIM)}
    current = {"loc": torch.zeros(4, ACTION_DIM), "scale": torch.ones(4, ACTION_DIM)}
    current["loc"][:, MOTOR_DIM:] = 5.0
    valid = torch.ones(4, dtype=torch.bool)

    torch.testing.assert_close(head.kl_from_params(reference, current, valid), torch.zeros(4))

    current["loc"][:, 0] = 1.0
    torch.testing.assert_close(
        head.kl_from_params(reference, current, valid), torch.full((4,), 0.5)
    )


def test_untrained_head_holds_the_gaze_still_and_moves_the_motor() -> None:
    torch.manual_seed(0)
    head = _head()

    loc = head.predict({"emb": torch.randn(64, EMB_DIM)})["loc"]

    torch.testing.assert_close(loc[:, MOTOR_DIM:], torch.zeros(64, ACTION_DIM - MOTOR_DIM))
    assert loc[:, :MOTOR_DIM].abs().max() > 0.1


CHUNKED = {
    "action_chunk_size": 3,
    "predict_outputs": {
        "loc": "loc",
        "scale": "scale",
        "action": "action",
        "mode": "mode",
        "log_prob": "log_prob",
        "entropy": "entropy",
    },
}


def test_chunked_head_scores_each_control_on_its_motor_dims() -> None:
    torch.manual_seed(0)
    head = _head(**CHUNKED)

    sampled = head.predict({"emb": torch.randn(8, EMB_DIM)})

    action, loc, scale = sampled["action"], sampled["loc"], sampled["scale"]
    assert action.shape == (8, 3, ACTION_DIM)
    terms = torch.distributions.Normal(loc, scale).log_prob(action)[..., :MOTOR_DIM]
    torch.testing.assert_close(sampled["per_control_log_prob"], terms.sum(dim=-1))
    torch.testing.assert_close(sampled["log_prob"], terms.sum(dim=(-2, -1)))
    # Every control's gaze mean starts at zero.
    torch.testing.assert_close(loc[..., MOTOR_DIM:], torch.zeros(8, 3, ACTION_DIM - MOTOR_DIM))


def test_chunked_head_moves_the_gaze_with_its_first_control_only() -> None:
    torch.manual_seed(0)
    head = _head(**CHUNKED)
    with torch.no_grad():
        head.mean_layer.weight.normal_()

    sampled = head.predict({"emb": torch.randn(8, EMB_DIM)})

    action, mode, loc, scale = (sampled[key] for key in ("action", "mode", "loc", "scale"))
    held = torch.zeros(8, 2, ACTION_DIM - MOTOR_DIM)
    for executed in (action, mode):
        torch.testing.assert_close(executed[:, 1:, MOTOR_DIM:], held)
        assert executed[:, 0, MOTOR_DIM:].abs().min() > 0.0
        # Every control keeps its motor part.
        assert executed[..., :MOTOR_DIM].abs().min() > 0.0
    torch.testing.assert_close(mode[:, 0], loc[:, 0])
    torch.testing.assert_close(mode[..., :MOTOR_DIM], loc[..., :MOTOR_DIM])
    # The mean the learner reads is left whole, and its first control's gaze is the move's.
    assert loc[:, 1:, MOTOR_DIM:].abs().min() > 0.0
    gaze_loc, gaze_scale = executed_gaze_params(
        loc, scale, gaze_action_dim=ACTION_DIM - MOTOR_DIM, chunked=True
    )
    torch.testing.assert_close(gaze_loc, loc[:, 0, MOTOR_DIM:])
    torch.testing.assert_close(gaze_scale, scale[:, 0, MOTOR_DIM:])


def test_single_control_gaze_params_are_the_gaze_dims() -> None:
    loc, scale = torch.randn(4, ACTION_DIM), torch.rand(4, ACTION_DIM)

    gaze_loc, gaze_scale = executed_gaze_params(
        loc, scale, gaze_action_dim=ACTION_DIM - MOTOR_DIM, chunked=False
    )

    torch.testing.assert_close(gaze_loc, loc[:, MOTOR_DIM:])
    torch.testing.assert_close(gaze_scale, scale[:, MOTOR_DIM:])


def test_chunked_head_refuses_a_deterministic_action_that_is_not_its_mode() -> None:
    with pytest.raises(ValueError, match="must wire `mode: mode`.*got None"):
        _head(action_chunk_size=3)
    # A deterministic rollout reads the bus key, so the mode under another key is not read.
    elsewhere = {**CHUNKED["predict_outputs"], "mode": "gaze_mode"}
    with pytest.raises(ValueError, match="must wire `mode: mode`.*got 'gaze_mode'"):
        _head(action_chunk_size=3, predict_outputs=elsewhere)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"gaze_action_dim": 0}, "gaze_action_dim must leave motor dims"),
        ({"gaze_action_dim": ACTION_DIM}, "gaze_action_dim must leave motor dims"),
        ({"sigma_mode": "predicted_full"}, "independent, unsquashed Gaussians"),
    ],
)
def test_head_refuses_configs_whose_likelihoods_do_not_separate(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _head(**overrides)


def _loss(scale: float = 1e-4) -> GazeBCLoss:
    return GazeBCLoss(name="gaze_bc_loss", weight=20.0, scale=scale, dist_ctx=DistributedContext())


def test_gaze_loss_is_the_valid_samples_distance_to_the_label_plus_the_scale_gap() -> None:
    loc = torch.tensor([[0.3, 0.4], [1.0, 1.0], [0.0, 0.0]], requires_grad=True)
    label = torch.zeros(3, 2)
    gaze_scale = torch.tensor([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], requires_grad=True)
    valid = torch.tensor([True, False, True])

    loss, metrics = _loss(scale=0.1).compute(
        gaze_loc=loc, gaze_scale=gaze_scale, gaze_teacher_action=label, gaze_teacher_valid=valid
    )

    # Smooth-L1 of 0.5 against 0.1 is 0.5 * 0.4^2 = 0.08 per dim; distances are 0.5 and 0.
    assert float(loss) == pytest.approx((0.5 + 0.08 + 0.0 + 0.08) / 2.0)
    assert float(metrics["gaze_bc_distance"]) == pytest.approx(0.25)
    assert float(metrics["gaze_bc_scale"]) == pytest.approx(0.5)
    assert float(metrics["gaze_bc_valid_fraction"]) == pytest.approx(2.0 / 3.0)
    loss.backward()
    # The invalid sample pulls on nothing, and a mean already on its label has a finite pull.
    torch.testing.assert_close(loc.grad[1], torch.zeros(2))
    torch.testing.assert_close(gaze_scale.grad[1], torch.zeros(2))
    assert torch.isfinite(loc.grad).all()
    torch.testing.assert_close(loc.grad[0], torch.tensor([0.3, 0.4]))


def test_gaze_loss_with_no_valid_label_is_zero() -> None:
    loc = torch.ones(4, 2, requires_grad=True)

    loss, _ = _loss().compute(
        gaze_loc=loc,
        gaze_scale=torch.ones(4, 2),
        gaze_teacher_action=torch.zeros(4, 2),
        gaze_teacher_valid=torch.zeros(4, dtype=torch.bool),
    )

    assert float(loss) == 0.0
    loss.backward()
    torch.testing.assert_close(loc.grad, torch.zeros(4, 2))


def test_gaze_loss_takes_no_gradient_from_a_label_that_is_not_valid() -> None:
    # An env may leave a label it does not define unset; masked after the norm, its NaN
    # would reach the mean's gradient with the loss itself still finite.
    loc = torch.tensor([[0.3, 0.4], [1.0, 1.0]], requires_grad=True)
    label = torch.tensor([[0.0, 0.0], [float("nan"), float("nan")]])

    loss, metrics = _loss(scale=0.5).compute(
        gaze_loc=loc,
        gaze_scale=torch.full((2, 2), 0.5),
        gaze_teacher_action=label,
        gaze_teacher_valid=torch.tensor([True, False]),
    )

    assert float(loss) == pytest.approx(0.5)
    assert float(metrics["gaze_bc_distance"]) == pytest.approx(0.5)
    loss.backward()
    torch.testing.assert_close(loc.grad, torch.tensor([[0.6, 0.8], [0.0, 0.0]]))


def test_gaze_loss_refuses_a_non_positive_teacher_scale() -> None:
    with pytest.raises(ValueError, match="gaze scale must be positive"):
        _loss(scale=0.0)


class _Recorder(GazeTeacherRolloutPolicy):
    """The rollout policy's recording alone, without a policy to wrap."""

    def __init__(self) -> None:
        self._obs_transform = None
        self._last_masks = None
        self._env_stated = {}


def test_rollout_records_the_label_of_the_observation_acted_on() -> None:
    recorder = _Recorder()
    action = torch.tensor([[0.5, -0.5], [0.0, 0.0]])
    valid = torch.tensor([[1.0], [0.0]])
    info = {"aux_info": {GAZE_TEACHER_ACTION_KEY: action, GAZE_TEACHER_VALID_KEY: valid}}

    recorder.observe_step(info)
    # The env reuses its buffers before the record is stored.
    action.zero_()
    valid.zero_()
    records = recorder.extra_records({}, {})

    torch.testing.assert_close(
        records[GAZE_TEACHER_ACTION_KEY], torch.tensor([[0.5, -0.5], [0.0, 0.0]])
    )
    assert records[GAZE_TEACHER_VALID_KEY].tolist() == [True, False]
    assert records[GAZE_TEACHER_VALID_KEY].dtype == torch.bool
    # The collector must not also store the labels as auxiliary targets.
    assert recorder.is_observed_aux_key(GAZE_TEACHER_ACTION_KEY)
    assert recorder.is_observed_aux_key(GAZE_TEACHER_VALID_KEY)
    assert not recorder.is_observed_aux_key("object_pos")


def test_rollout_refuses_a_step_without_info() -> None:
    with pytest.raises(ValueError, match="the collector passed none"):
        _Recorder().observe_step(None)


def test_algorithm_is_registered_in_the_ppo_family() -> None:
    assert get_algorithm_class(FOVEATED_PPO) is FoveatedPPO
    assert get_algorithm_config_family(FOVEATED_PPO) == "ppo"
    assert "gaze_bc" in FoveatedPPO.EXTRA_CONFIG_KEYS
    # A host that collects in another process builds the rollout policy alone.
    assert ALGORITHMS[FOVEATED_PPO].assemble_rollout_policy is assemble_foveated_rollout_policy


NUM_ENVS, HORIZON, SEQ_LENGTH, OBS_DIM = 4, 8, 4, 6
# A target surrogate hard-snapped to the update-start policy every update, the behaviour
# ratio's cap out of reach.
TARGET_SURROGATE = {
    "policy_surrogate": "ppo_with_target",
    "target_tau": 1.0,
    "target_update_freq": 1,
    "surrogate_clip": "standard",
    "target_ratio_clip": 1e9,
}


def _recurrent_foveated_ppo(
    policy_seed: int,
    surrogate: dict[str, object],
    instruction: dict[str, object] | None = None,
    head: dict[str, str | float] | None = None,
) -> FoveatedPPO:
    """A recurrent motor/gaze policy under FoveatedPPO, its update split into micro-batches
    and its observations normalized; ``surrogate`` adds to its algorithm config,
    ``instruction`` an instruction block that reads the observation ``instruction_code``,
    and ``head`` to the action head's fields."""
    torch.manual_seed(policy_seed)
    code = {"shape": [INSTRUCTION_CODE_BITS], "dtype": "float32"}
    policy = ComposedPolicy(
        {
            "obs_keys": ["obs"],
            "obs_specs": {
                "obs": {"shape": [OBS_DIM], "dtype": "float32"},
                **({} if instruction is None else {"instruction_code": code}),
            },
            "graph": {
                **({} if instruction is None else {"instruction_tokens": instruction}),
                "encoder": {
                    "type": "LSTMEncoderBlock",
                    "inputs": {"x": "obs", "dones": "_dones"},
                    "predict_inputs": {"x": "obs"},
                    "outputs": {"embedding": "emb"},
                    "input_dim": OBS_DIM,
                    "lstm_units": 16,
                    "lstm_layers": 1,
                    "mlp_units": [EMB_DIM],
                    "activation": "elu",
                    "layer_norm": True,
                    "before_mlp": True,
                    "concat_input": False,
                    "concat_output": False,
                },
                "action_head": _head_fields(**(head or {})),
                "value_head": {
                    "type": "LinearValueHeadBlock",
                    "inputs": {"emb": "emb"},
                    "outputs": {"value": "value"},
                    "input_dim": EMB_DIM,
                },
            },
        },
        num_envs=NUM_ENVS,
    )
    samples = NUM_ENVS * HORIZON
    cfg = {
        "obs_shape": (OBS_DIM,),
        "action_shape": (ACTION_DIM,),
        "num_envs": NUM_ENVS,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "minibatch_size": samples // 2,
        "micro_batch_size": samples // 4,
        "num_epochs": 3,
        "clip_eps": 0.2,
        "seq_length": SEQ_LENGTH,
        "normalization": {"obs": {"enabled": True, "clip": 5.0}},
        "gaze_bc": {"weight": 1.0, "scale": 0.05},
        **surrogate,
    }
    return FoveatedPPO(
        policy, SlotBuffer(horizon=HORIZON, slots_per_round=NUM_ENVS, device="cpu"), cfg
    )


def _collect(algo: FoveatedPPO, update: int, behaviour_log_prob_offset: float) -> None:
    """One horizon of a random env, as dex-rl's collector stores it; the stored behaviour
    log-probs are moved by ``behaviour_log_prob_offset``, as data a policy version behind
    reaches the learner."""
    gen = torch.Generator().manual_seed(100 + update)
    torch.manual_seed(100 + update)
    buffer = algo.buffer
    handle = buffer.begin_rollout(policy_version=update)
    for step in range(HORIZON):
        label = torch.rand(NUM_ENVS, 2, generator=gen) * 2.0 - 1.0
        valid = (torch.rand(NUM_ENVS, 1, generator=gen) > 0.3).float()
        algo.rollout_policy.observe_step(
            {"aux_info": {GAZE_TEACHER_ACTION_KEY: label, GAZE_TEACHER_VALID_KEY: valid}}
        )
        window_start = step % SEQ_LENGTH == 0
        if window_start:
            # The learner replays each BPTT window from the state the policy acted in.
            algo.rollout_policy.snapshot_rnn_state()
        record = algo.rollout_policy.act({"obs": torch.randn(NUM_ENVS, OBS_DIM, generator=gen)})
        extras = {}
        for key, value in record.extras.items():
            if not is_rnn_state_key(key):
                extras[key] = value
            elif window_start:
                buffer.add_state_snapshot(handle, key, value)
        if "truncated" in buffer.timestep_keys:
            extras["truncated"] = torch.zeros(NUM_ENVS, dtype=torch.bool)
        reward = torch.randn(NUM_ENVS, generator=gen)
        done = torch.zeros(NUM_ENVS, dtype=torch.bool)
        algo.reward_normalizer.update_stats(reward, done)
        buffer.add_timestep(
            handle,
            **{k: v.float() for k, v in algo.rollout_policy.last_obs.items()},
            action=record.action,
            log_prob=record.log_prob + behaviour_log_prob_offset,
            value=record.value,
            reward=reward,
            done=done,
            **extras,
        )
    terminal_value = algo.rollout_policy.estimate_value(
        {"obs": torch.randn(NUM_ENVS, OBS_DIM, generator=gen)}
    )
    buffer.set_batch_tensor(handle, "terminal_value", terminal_value)
    buffer.set_batch_tensor(
        handle, "terminal_done", torch.zeros_like(terminal_value, dtype=torch.bool)
    )
    buffer.end_rollout(handle)


def _train(algo: FoveatedPPO, behaviour_log_prob_offset: float = 0.0) -> list[dict[str, float]]:
    logs = []
    for update in range(2):
        _collect(algo, update, behaviour_log_prob_offset)
        logs.append(algo.update())
    return logs


def test_image_augmentation_at_collection_is_refused() -> None:
    # The rebuilt rollout policy carries no observation transform, so the stock one's
    # augmentation would be dropped without a word.
    with pytest.raises(ValueError, match="collects without image augmentation.*'obs'"):
        _recurrent_foveated_ppo(0, {"vision_obs_keys": ["obs"]})


def test_a_fixed_sigma_which_the_gaze_scale_cannot_follow_is_refused() -> None:
    with pytest.raises(ValueError, match=r"gaze_bc\.scale, which a fixed sigma cannot follow"):
        _recurrent_foveated_ppo(0, {}, head={"sigma_mode": "fixed", "fixed_sigma": 0.3})


def test_learners_kl_of_one_control_ignores_the_gaze() -> None:
    # One control per decision carries no validity mask, so the update's KL is not the
    # head's chunk KL: it must still leave out the gaze, which the cloning loss moves.
    algo = _recurrent_foveated_ppo(0, {})
    stored = {"loc": torch.zeros(4, ACTION_DIM), "scale": torch.ones(4, ACTION_DIM)}
    pre_step = {"loc": torch.zeros(4, ACTION_DIM), "scale": torch.ones(4, ACTION_DIM)}
    pre_step["loc"][:, MOTOR_DIM:] = 5.0
    pre_step["scale"][:, MOTOR_DIM:] = 0.05
    log_prob = torch.zeros(4)

    assert float(algo._compute_kl(stored, log_prob, pre_step)) == 0.0

    pre_step["loc"][:, 0] = 1.0
    assert float(algo._compute_kl(stored, log_prob, pre_step)) == pytest.approx(0.5)


VOCABULARY = ("Pick up the bowl.", "Pick up the cup.")
IGNORE_CODE = {"obs": {"enabled": True, "clip": 5.0, "ignore_keys": ["instruction_code"]}}


@pytest.fixture
def instruction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """An instruction block's fields, with token features of ``VOCABULARY`` in place of a
    text encoder's."""
    table = (torch.zeros(2, 3, 8, dtype=torch.bfloat16), torch.zeros(2, 3, dtype=torch.bool))
    monkeypatch.setattr(
        "dex_rl.nn.blocks.encoders.instruction_tokens.load_instruction_tokens",
        lambda *_, **__: table,
    )
    instructions_path = tmp_path / "instructions.json"
    instructions_path.write_text(json.dumps(VOCABULARY))
    return {
        "type": "InstructionTokensBlock",
        "inputs": {"code": "instruction_code"},
        "outputs": {"tokens": "language_tokens", "padding": "language_padding"},
        "instructions_path": str(instructions_path),
        "encoder_checkpoint": "test/encoder",
        "encoder_revision": "abc123",
        "max_tokens": 8,
        "language_dim": 8,
        "cache_dir": str(tmp_path),
        "encoding_device": "cpu",
        "width": 8,
    }


def test_rollout_that_records_the_gaze_label_checks_the_envs_vocabulary(
    instruction: dict[str, object],
) -> None:
    algo = _recurrent_foveated_ppo(0, {"normalization": IGNORE_CODE}, instruction)
    aux = {
        GAZE_TEACHER_ACTION_KEY: torch.zeros(NUM_ENVS, 2),
        GAZE_TEACHER_VALID_KEY: torch.ones(NUM_ENVS, 1),
        VOCABULARY_DIGEST_KEY: torch.full((NUM_ENVS, 1), vocabulary_digest(VOCABULARY[::-1])),
    }

    with pytest.raises(
        ValueError,
        match=rf"{VOCABULARY_DIGEST_KEY} is \d+, not the \d+ that policy block "
        r"'instruction_tokens' \(InstructionTokensBlock\) holds as 'vocabulary_id'",
    ):
        algo.rollout_policy.observe_step({"aux_info": aux})

    aux[VOCABULARY_DIGEST_KEY] = torch.full((NUM_ENVS, 1), vocabulary_digest(VOCABULARY))
    algo.rollout_policy.observe_step({"aux_info": aux})
    for key in aux:
        assert algo.rollout_policy.is_observed_aux_key(key)


def test_normalizing_the_instruction_code_is_refused(instruction: dict[str, object]) -> None:
    # The helper's config normalizes every observation.
    with pytest.raises(
        ValueError,
        match=r"'instruction_tokens' \(InstructionTokensBlock\).*'instruction_code'"
        r".*normalization\.obs\.ignore_keys",
    ):
        _recurrent_foveated_ppo(0, {}, instruction)

    algo = _recurrent_foveated_ppo(0, {"normalization": IGNORE_CODE}, instruction)
    assert sorted(algo.policy.obs_normalizer.norms) == ["obs"]


def _assert_same_parameters(a: FoveatedPPO, b: FoveatedPPO) -> None:
    for (name, pa), pb in zip(a.policy.named_parameters(), b.policy.parameters(), strict=True):
        torch.testing.assert_close(pa, pb, atol=1e-5, rtol=1e-5, msg=f"policy parameter {name}")


def test_micro_batches_weigh_the_gaze_loss_by_the_minibatchs_valid_labels() -> None:
    # The labels' validity is random per sample, so a minibatch's micro-batches hold unequal
    # counts of valid labels; each is still weighed by the minibatch's count, and the update is
    # the one the minibatch taken whole gives. SGD, so the step is the gradient.
    sgd = {"optimizer": {"type": "torch.optim.SGD", "lr": 1e-2}}
    split = _recurrent_foveated_ppo(0, sgd)
    whole = _recurrent_foveated_ppo(0, {**sgd, "micro_batch_size": None})
    assert split.micro_batch_size is not None and whole.micro_batch_size is None

    split_logs, whole_logs = _train(split), _train(whole)

    _assert_same_parameters(split, whole)
    for split_log, whole_log in zip(split_logs, whole_logs, strict=True):
        for key in ("gaze_bc_loss", "gaze_bc_distance"):
            assert split_log[key] == pytest.approx(whole_log[key], abs=1e-5)
    assert whole_logs[-1]["gaze_bc_loss"] != 0.0


def test_target_surrogate_on_policy_trains_as_ppo() -> None:
    # On data the update-start policy collected, the target's log-prob (the pre-pass's,
    # motor dims only, over the recurrent windows and micro-batches) is the stored one, so the
    # surrogate is PPO's and the two land on the same policy.
    ppo = _recurrent_foveated_ppo(0, {})
    target = _recurrent_foveated_ppo(0, TARGET_SURROGATE)

    ppo_logs, target_logs = _train(ppo), _train(target)

    _assert_same_parameters(ppo, target)
    for ppo_log, target_log in zip(ppo_logs, target_logs, strict=True):
        assert target_log["policy_loss"] == pytest.approx(ppo_log["policy_loss"], abs=1e-5)
        assert target_log["gaze_bc_loss"] == pytest.approx(ppo_log["gaze_bc_loss"], abs=1e-5)
    assert ppo_logs[-1]["policy_loss"] != 0.0


def test_target_surrogate_clips_against_the_update_start_policy_not_the_behaviour() -> None:
    # Stored log-probs a policy version behind move PPO's ratio but not the target's: its
    # update is the one on-policy data would give.
    on_policy = _recurrent_foveated_ppo(0, TARGET_SURROGATE)
    stale = _recurrent_foveated_ppo(0, TARGET_SURROGATE)
    stale_ppo = _recurrent_foveated_ppo(0, {})

    _train(on_policy)
    stale_logs = _train(stale, behaviour_log_prob_offset=0.7)
    _train(stale_ppo, behaviour_log_prob_offset=0.7)

    _assert_same_parameters(on_policy, stale)
    assert stale_logs[-1]["kl_vs_behavior"] > 0.1
    moved = [
        not torch.allclose(a, b, atol=1e-5)
        for a, b in zip(on_policy.policy.parameters(), stale_ppo.policy.parameters(), strict=True)
    ]
    assert any(moved)
