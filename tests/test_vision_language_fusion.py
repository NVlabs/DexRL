"""Tests for the blocks that read an image's tokens in the light of an instruction."""

import json
from pathlib import Path

import pytest
import torch

from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.models.factory import attach_inference_normalizers, restore_normalizers
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.nn.blocks.encoders import InstructionTokensBlock
from dex_rl.nn.blocks.fusion import VisionLanguageFusionBlock
from dex_rl.nn.blocks.fusion.vision_language import cross_modal_attention
from dex_rl.nn.text.instruction_table import (
    INSTRUCTION_CODE_BITS,
    VOCABULARY_DIGEST_KEY,
    encode_instruction_index,
    vocabulary_digest,
)
from dex_rl.utils.normalization import parse_normalization_cfg
from dex_rl.utils.running_norm import RunningNormDict
from neural_blocks import build_block_from_dict
from neural_blocks.utils.yaml_load import load_yaml
from tests.fixtures import make_policy, make_policy_cfg

VISION_DIM, NUM_TOKENS, WIDTH, CHANNELS = 12, 9, 16, 3
# The summary, then every image token's channels.
EMBEDDING_DIM = WIDTH + NUM_TOKENS * CHANNELS
LANGUAGE_TOKENS, LANGUAGE_DIM = 5, 20


def _fusion(**overrides: object) -> VisionLanguageFusionBlock:
    fields = {
        "type": "VisionLanguageFusionBlock",
        "inputs": {
            "vision_tokens": "vision_tokens",
            "language_tokens": "language_tokens",
            "language_padding": "language_padding",
        },
        "outputs": {"embedding": "embedding"},
        "vision_dim": VISION_DIM,
        "num_tokens": NUM_TOKENS,
        "width": WIDTH,
        "heads": 4,
        "blocks": 2,
        "spatial_channels": CHANNELS,
    }
    return build_block_from_dict({**fields, **overrides})


def _embed(
    block: VisionLanguageFusionBlock,
    tokens: torch.Tensor,
    language: torch.Tensor,
    padding: torch.Tensor | None = None,
) -> torch.Tensor:
    if padding is None:
        padding = torch.zeros(language.shape[:-1], dtype=torch.bool)
    return block(
        {"vision_tokens": tokens, "language_tokens": language, "language_padding": padding}
    )["embedding"]


def _language(*leading: int) -> torch.Tensor:
    return torch.randn(*leading, LANGUAGE_TOKENS, WIDTH)


def test_embedding_is_the_summary_and_every_tokens_channels() -> None:
    torch.manual_seed(0)
    block = _fusion()

    embedding = _embed(block, torch.randn(5, NUM_TOKENS, VISION_DIM), _language(5))

    assert embedding.shape == (5, EMBEDDING_DIM)


def test_a_sequence_is_embedded_step_by_step() -> None:
    torch.manual_seed(0)
    block = _fusion()
    tokens = torch.randn(3, 4, NUM_TOKENS, VISION_DIM)
    language = _language(3, 4)

    embedding = _embed(block, tokens, language)

    assert embedding.shape == (3, 4, EMBEDDING_DIM)
    flat = _embed(block, tokens.flatten(0, 1), language.flatten(0, 1))
    torch.testing.assert_close(embedding, flat.reshape(3, 4, -1), atol=1e-6, rtol=0.0)


def _parts(block: VisionLanguageFusionBlock, *inputs: torch.Tensor):
    embedding = _embed(block, *inputs)
    return embedding[:, :WIDTH], embedding[:, WIDTH:].reshape(-1, NUM_TOKENS, CHANNELS)


def test_no_token_attends_within_its_own_modality_or_to_padding() -> None:
    padding = torch.zeros(2, LANGUAGE_TOKENS, dtype=torch.bool)
    padding[1, :2] = True

    allowed = cross_modal_attention(NUM_TOKENS, padding)

    assert allowed.shape == (
        2,
        1,
        1 + NUM_TOKENS + LANGUAGE_TOKENS,
        1 + NUM_TOKENS + LANGUAGE_TOKENS,
    )
    full = allowed[0, 0]
    image = slice(1, 1 + NUM_TOKENS)
    text = slice(1 + NUM_TOKENS, None)
    assert not full[image, image].any()
    assert not full[text, text].any()
    # Each modality reads the other and the summary; the summary reads everything.
    assert full[image, text].all() and full[text, image].all()
    assert full[image, 0].all() and full[text, 0].all()
    assert full[0].all()
    # The second sample's first two instruction positions are padding: nothing reads them,
    # and everything else is as in the first.
    padded = allowed[1, 0]
    hidden = [1 + NUM_TOKENS, 2 + NUM_TOKENS]
    assert not padded[:, hidden].any()
    kept = [column for column in range(full.shape[1]) if column not in hidden]
    assert torch.equal(padded[:, kept], full[:, kept])


def test_an_image_token_reads_the_instruction_and_not_its_neighbours() -> None:
    """With one layer a token's channels come from itself and the instruction alone; the
    summary, which attends to everything, is how a second layer tells it of the rest."""
    torch.manual_seed(0)
    tokens = torch.randn(2, NUM_TOKENS, VISION_DIM)
    language = _language(2)
    moved_token = tokens.clone()
    moved_token[:, 3] += 1.0

    one_layer = _fusion(blocks=1)
    summary, spatial = _parts(one_layer, tokens, language)
    moved_summary, moved_spatial = _parts(one_layer, moved_token, language)
    others = [index for index in range(NUM_TOKENS) if index != 3]
    torch.testing.assert_close(moved_spatial[:, others], spatial[:, others])
    assert not torch.allclose(moved_spatial[:, 3], spatial[:, 3], atol=1e-4)
    assert not torch.allclose(moved_summary, summary, atol=1e-4)
    # Every token's channels follow the instruction.
    _, reworded = _parts(one_layer, tokens, _language(2))
    assert (reworded - spatial).abs().amax(dim=(0, 2)).min() > 1e-4

    two_layers = _fusion(blocks=2)
    _, spatial = _parts(two_layers, tokens, language)
    _, moved_spatial = _parts(two_layers, moved_token, language)
    assert (moved_spatial[:, others] - spatial[:, others]).abs().amax(dim=(0, 2)).min() > 1e-6


def test_padding_of_a_short_instruction_is_not_read() -> None:
    torch.manual_seed(0)
    block = _fusion()
    tokens = torch.randn(2, NUM_TOKENS, VISION_DIM)
    language = _language(2)
    padding = torch.zeros(2, LANGUAGE_TOKENS, dtype=torch.bool)
    padding[0, :2] = True
    changed = language.clone()
    changed[:, :2] = torch.randn(2, 2, WIDTH)

    embedding = _embed(block, tokens, language, padding)
    other = _embed(block, tokens, changed, padding)

    # Sample 0's first two positions are padding; sample 1's are real tokens.
    torch.testing.assert_close(other[0], embedding[0], atol=1e-6, rtol=0.0)
    assert not torch.allclose(other[1], embedding[1], atol=1e-4)


def test_tokens_keep_their_place() -> None:
    """The same token content at another place in the image reads differently."""
    torch.manual_seed(0)
    block = _fusion(blocks=1)
    with torch.no_grad():
        block.position_embedding.weight.normal_()
    tokens = torch.randn(1, 1, VISION_DIM).expand(2, NUM_TOKENS, VISION_DIM)
    _, per_token = _parts(block, tokens, _language(2))

    assert not torch.allclose(per_token[:, 0], per_token[:, 1], atol=1e-4)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"heads": 3}, "width 16 is not divisible by heads 3"),
        ({"blocks": 0}, "blocks must be positive"),
        ({"spatial_channels": 0}, "spatial_channels must be positive"),
    ],
)
def test_invalid_configs_are_refused(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _fusion(**overrides)


def test_inputs_of_another_shape_are_refused() -> None:
    block = _fusion()
    tokens = torch.zeros(2, NUM_TOKENS, VISION_DIM)

    with pytest.raises(ValueError, match="vision_tokens is"):
        _embed(block, torch.zeros(2, NUM_TOKENS + 1, VISION_DIM), _language(2))
    with pytest.raises(ValueError, match="language_tokens is"):
        _embed(block, tokens, _language(3))
    with pytest.raises(ValueError, match="language_padding is"):
        _embed(block, tokens, _language(2), torch.zeros(2, LANGUAGE_TOKENS))


VOCABULARY = ("Pick up the bowl.", "Pick up the cup.", "Pick up the horse.")


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> tuple[torch.Tensor, torch.Tensor]:
    """Token features of a three-instruction vocabulary in place of a text encoder's."""
    torch.manual_seed(0)
    features = torch.randn(3, LANGUAGE_TOKENS, LANGUAGE_DIM).to(torch.bfloat16)
    padding = torch.zeros(3, LANGUAGE_TOKENS, dtype=torch.bool)
    padding[0, :2] = True
    monkeypatch.setattr(
        "dex_rl.nn.blocks.encoders.instruction_tokens.load_instruction_tokens",
        lambda *_, **__: (features, padding),
    )
    return features, padding


def _lookup_fields(
    tmp_path: Path, vocabulary: tuple[str, ...] = VOCABULARY, **overrides: object
) -> dict[str, object]:
    instructions_path = tmp_path / "instructions.json"
    instructions_path.write_text(json.dumps(vocabulary))
    fields = {
        "type": "InstructionTokensBlock",
        "inputs": {"code": "code"},
        "outputs": {"tokens": "tokens", "padding": "padding"},
        "instructions_path": str(instructions_path),
        "encoder_checkpoint": "test/encoder",
        "encoder_revision": "abc123",
        "max_tokens": 8,
        "language_dim": LANGUAGE_DIM,
        "cache_dir": str(tmp_path),
        "encoding_device": "cpu",
        "width": WIDTH,
    }
    return {**fields, **overrides}


def _lookup(
    tmp_path: Path, vocabulary: tuple[str, ...] = VOCABULARY, **overrides: object
) -> InstructionTokensBlock:
    return build_block_from_dict(_lookup_fields(tmp_path, vocabulary, **overrides))


def test_lookup_gives_each_sample_its_instructions_projected_tokens(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    features, padding = table
    block = _lookup(tmp_path)
    index = torch.tensor([2, 0, 0, 1])
    code = encode_instruction_index(index)

    output = block({"code": code})

    assert output["tokens"].shape == (4, LANGUAGE_TOKENS, WIDTH)
    expected = block.projection(features.float())[index]
    torch.testing.assert_close(output["tokens"], expected)
    assert torch.equal(output["padding"], padding[index])
    # A sequence of codes keeps its leading axes.
    sequence = block({"code": code.reshape(2, 2, -1)})
    torch.testing.assert_close(sequence["tokens"], expected.reshape(2, 2, LANGUAGE_TOKENS, WIDTH))
    assert sequence["padding"].shape == (2, 2, LANGUAGE_TOKENS)


def test_lookup_trains_its_projection_and_not_the_features(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    block = _lookup(tmp_path)

    assert {name for name, _ in block.named_parameters()} == {
        "projection.weight",
        "projection.bias",
    }
    assert int(block.vocabulary_id) == vocabulary_digest(VOCABULARY)


def test_lookup_refuses_a_code_that_is_not_a_place_in_the_vocabulary(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    block = _lookup(tmp_path)

    with pytest.raises(ValueError, match=r"not \(B, \[T,\] 16\)"):
        block({"code": torch.zeros(4, 1)})
    with pytest.raises(IndexError):
        block({"code": encode_instruction_index(torch.tensor([3]))})


def test_lookup_refuses_features_of_another_width_or_vocabulary(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    with pytest.raises(ValueError, match="as the config states"):
        _lookup(tmp_path, language_dim=LANGUAGE_DIM + 1)

    saved = _lookup(tmp_path).state_dict()
    with pytest.raises(ValueError, match="another vocabulary's"):
        _lookup(tmp_path, VOCABULARY[::-1]).load_state_dict(saved)


@pytest.mark.parametrize("kept", [("features", "padding"), ("features",), ("padding",)])
def test_lookup_refuses_table_rows_saved_without_their_vocabulary(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor], kept: tuple[str, ...]
) -> None:
    saved = _lookup(tmp_path).state_dict()
    rows = {name: saved[name] for name in kept}
    checkpoint = tmp_path / "rows.pt"
    torch.save(rows, checkpoint)

    # A block's own checkpoint loads non-strictly, so a missing key alone stops nothing.
    with pytest.raises(ValueError, match=r"InstructionTokensBlock.*without vocabulary_id"):
        _lookup(tmp_path, VOCABULARY[::-1], checkpoint=str(checkpoint))
    # Inside a policy the key is named as the policy's state names it.
    policy = torch.nn.ModuleDict({"instruction": _lookup(tmp_path)})
    with pytest.raises(ValueError, match=r"without instruction\.vocabulary_id"):
        policy.load_state_dict(
            {f"instruction.{name}": value for name, value in rows.items()}, strict=False
        )


def test_lookup_keeps_its_table_through_a_load_that_holds_none_of_it(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    saved = _lookup(tmp_path).state_dict()
    projection = {name: value for name, value in saved.items() if name.startswith("projection.")}
    block = _lookup(tmp_path, VOCABULARY[::-1])

    result = block.load_state_dict(projection, strict=False)

    assert sorted(result.missing_keys) == ["features", "padding", "vocabulary_id"]
    assert int(block.vocabulary_id) == vocabulary_digest(VOCABULARY[::-1])
    torch.testing.assert_close(block.projection.weight, saved["projection.weight"])


def test_presets_build_their_blocks_once_the_wiring_is_set(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    instructions_path = tmp_path / "instructions.json"
    instructions_path.write_text(json.dumps(VOCABULARY))
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        f"""
instruction_tokens:
  _include: dexrl:blocks/encoders/instruction_tokens.yaml
  instructions_path: {instructions_path}
  language_dim: {LANGUAGE_DIM}
  cache_dir: {tmp_path}
  width: 256
  inputs: {{code: code}}
  outputs: {{tokens: language_tokens, padding: language_padding}}
fusion:
  _include: dexrl:blocks/fusion/vision_language_fusion.yaml
  vision_dim: {VISION_DIM}
  num_tokens: {NUM_TOKENS}
  inputs:
    vision_tokens: vision_tokens
    language_tokens: language_tokens
    language_padding: language_padding
  outputs: {{embedding: embedding}}
"""
    )
    graph = load_yaml(str(recipe))

    lookup = build_block_from_dict(graph["instruction_tokens"])
    fusion = build_block_from_dict(graph["fusion"])

    language = lookup({"code": encode_instruction_index(torch.tensor([2, 0]))})
    embedding = fusion({"vision_tokens": torch.randn(2, NUM_TOKENS, VISION_DIM), **language})
    # The preset's width and spatial_channels.
    assert embedding["embedding"].shape == (2, 256 + NUM_TOKENS * 4)


def test_lookup_refuses_an_instructions_path_relative_to_the_working_directory(
    table: tuple[torch.Tensor, torch.Tensor], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="absolute path or pkg:"):
        _lookup(tmp_path, instructions_path="instructions.json")


JOINTS = 6
OBS_SHAPES = {"instruction_code": (INSTRUCTION_CODE_BITS,), "joint_pos": (JOINTS,)}
# The first digit is set in nine rows of ten: whitened, it falls below the half it is read by.
INDEX = torch.tensor([1] * 9 + [0])
REFUSAL = (
    r"'instruction_tokens' \(InstructionTokensBlock\).*'code'.*'instruction_code'"
    r".*normalization\.obs\.ignore_keys"
)


def _policy(tmp_path: Path, **overrides: object) -> ComposedPolicy:
    """A policy whose instruction block reads the observation ``instruction_code``."""
    wiring = {
        "inputs": {"code": "instruction_code"},
        "outputs": {"tokens": "language_tokens", "padding": "language_padding"},
    }
    lookup = _lookup_fields(tmp_path, **{**wiring, **overrides})
    obs_specs = {
        key: {"shape": list(shape), "dtype": "float32"} for key, shape in OBS_SHAPES.items()
    }
    return ComposedPolicy({"obs_specs": obs_specs, "graph": {"instruction_tokens": lookup}})


def _observations() -> dict[str, torch.Tensor]:
    return {
        "instruction_code": encode_instruction_index(INDEX),
        "joint_pos": torch.randn(10, JOINTS),
    }


def _normalizer(ignore_keys: list[str]) -> RunningNormDict:
    normalizer = RunningNormDict(OBS_SHAPES, ignore_keys=ignore_keys, clip=5.0)
    normalizer.update(_observations())
    normalizer.eval()
    return normalizer


def test_policy_refuses_a_normalizer_that_tracks_the_instruction_code(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    policy = _policy(tmp_path)

    with pytest.raises(ValueError, match=REFUSAL):
        policy.set_obs_normalizer(_normalizer([]))

    assert policy.obs_normalizer is None


def test_policy_hands_the_block_an_ignored_code_as_the_env_wrote_it(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    features, padding = table
    policy = _policy(tmp_path)
    observations = _observations()

    policy.set_obs_normalizer(_normalizer(["instruction_code"]))

    expected = policy.blocks["instruction_tokens"].projection(features.float())[INDEX]
    for bus in (policy.forward(observations), policy.predict(observations)):
        torch.testing.assert_close(bus["language_tokens"], expected)
        assert torch.equal(bus["language_padding"], padding[INDEX])
        # The other observations are still normalized.
        assert not torch.equal(bus["joint_pos"], observations["joint_pos"])


def test_policy_refuses_an_instruction_code_wired_by_position(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    # The observation the code comes from is found by the input's name.
    with pytest.raises(ValueError, match=r"must be mappings naming 'code'.*\['instruction_code'\]"):
        _policy(tmp_path, inputs=["instruction_code"])
    with pytest.raises(ValueError, match=r"must be mappings naming 'code'.*\['instruction_code'\]"):
        _policy(tmp_path, predict_inputs=["instruction_code"])


def test_policy_refuses_an_instruction_code_that_is_not_the_observation(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    # Behind a block that copies the observation to another bus key, the normalizer's
    # refusal would look for a key the normalizer does not track.
    with pytest.raises(
        ValueError,
        match=r"'code' input as the env wrote it, so it must be wired to an observation "
        r".*not to the bus key 'copied_code'",
    ):
        _policy(tmp_path, inputs={"code": "copied_code"})


def test_the_rollout_side_and_a_checkpoint_refuse_to_normalize_the_instruction_code(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    obs = {"enabled": True, "clip": 5.0}
    algo_cfg = {"normalization": {"obs": obs}, "obs_keys_shapes": OBS_SHAPES}
    saved = {
        f"_obs_norm_module.{key}": value for key, value in _normalizer([]).state_dict().items()
    }

    # A host that collects in another process, and a checkpoint of such a run.
    with pytest.raises(ValueError, match=REFUSAL):
        attach_inference_normalizers(_policy(tmp_path), algo_cfg, "cpu")
    with pytest.raises(ValueError, match=REFUSAL):
        restore_normalizers(
            _policy(tmp_path), saved, "cpu", normalization=parse_normalization_cfg(algo_cfg)
        )

    obs["ignore_keys"] = ["instruction_code"]
    policy = _policy(tmp_path)
    attach_inference_normalizers(policy, algo_cfg, "cpu")
    assert sorted(policy.obs_normalizer.norms) == ["joint_pos"]


# A real digest: 63 bits, more than a float carries.
DIGEST = vocabulary_digest(VOCABULARY)


def _info(digest: int) -> dict[str, dict[str, torch.Tensor]]:
    return {"aux_info": {VOCABULARY_DIGEST_KEY: torch.full((2, 1), digest)}}


def test_rollout_refuses_an_env_whose_indices_count_another_vocabulary(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """Whatever algorithm collects for it, a policy that reads an instruction acts only on
    an env whose instruction indices count the vocabulary its table holds."""
    with pytest.raises(
        ValueError,
        match=rf"{VOCABULARY_DIGEST_KEY} is {DIGEST + 1}, not the {DIGEST} that policy block "
        r"'instruction_tokens' \(InstructionTokensBlock\) holds as 'vocabulary_id'",
    ):
        RolloutPolicy(policy=_policy(tmp_path)).observe_step(_info(DIGEST + 1))
    # An env that does not say which vocabulary it counts cannot be checked.
    with pytest.raises(ValueError, match=rf"carries no {VOCABULARY_DIGEST_KEY}"):
        RolloutPolicy(policy=_policy(tmp_path)).observe_step({"aux_info": {}})
    with pytest.raises(ValueError, match=rf"no info to read {VOCABULARY_DIGEST_KEY} from"):
        RolloutPolicy(policy=_policy(tmp_path)).observe_step(None)
    # Each env states its own: one that counts another vocabulary is refused, whatever its row.
    mixed = _info(DIGEST)
    mixed["aux_info"][VOCABULARY_DIGEST_KEY][1, 0] = DIGEST + 1
    with pytest.raises(
        ValueError,
        match=rf"{VOCABULARY_DIGEST_KEY} is {DIGEST + 1}, not the {DIGEST} that .*, in 1 of 2 envs",
    ):
        RolloutPolicy(policy=_policy(tmp_path)).observe_step(mixed)

    rollout = RolloutPolicy(policy=_policy(tmp_path))
    rollout.observe_step(_info(DIGEST))
    # The vocabulary is fixed for the run, so only the first info is checked.
    rollout.observe_step(_info(DIGEST + 1))
    rollout.observe_step(None)
    # The digest is the check's, never a target the collector stores.
    assert rollout.is_observed_aux_key(VOCABULARY_DIGEST_KEY)


def test_a_dagger_teachers_vocabulary_is_checked_as_the_students_is(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """A teacher that reads an instruction labels every step the student takes, so the env's
    indices must count its vocabulary too."""
    teacher_cfg = make_policy_cfg(JOINTS, 2, hidden_dims=[8], obs_keys=("joint_pos",))
    teacher_cfg["obs_keys"].append("instruction_code")
    teacher_cfg["obs_specs"]["instruction_code"] = {
        "shape": [INSTRUCTION_CODE_BITS],
        "dtype": "float32",
    }
    lookup = _lookup_fields(
        tmp_path,
        inputs={"code": "instruction_code"},
        outputs={"tokens": "language_tokens", "padding": "language_padding"},
    )
    # A graph's heads come last.
    teacher_cfg["graph"] = {"instruction_tokens": lookup, **teacher_cfg["graph"]}
    rollout = DAggerRolloutPolicy(
        policy=make_policy(JOINTS, 2, hidden_dims=[8], obs_keys=("joint_pos",)),
        teacher_policy=ComposedPolicy(teacher_cfg),
    )

    with pytest.raises(
        ValueError,
        match=rf"{VOCABULARY_DIGEST_KEY} is {DIGEST + 1}, not the {DIGEST} that policy block "
        r"'instruction_tokens' \(InstructionTokensBlock\) holds as 'vocabulary_id'",
    ):
        rollout.observe_step(_info(DIGEST + 1))
    rollout.observe_step(_info(DIGEST))
    # The digest is the check's, never a target the collector stores.
    assert rollout.is_observed_aux_key(VOCABULARY_DIGEST_KEY)
    assert not rollout.is_observed_aux_key("object_pos")


def test_a_policy_holds_one_vocabulary_for_the_env_to_state(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """The env states one digest, so two instruction blocks, which could hold two
    vocabularies, are refused when the policy is built."""
    wiring = {
        "inputs": {"code": "instruction_code"},
        "outputs": {"tokens": "language_tokens", "padding": "language_padding"},
    }
    second = {**wiring, "outputs": {"tokens": "other_tokens", "padding": "other_padding"}}
    obs_specs = {
        key: {"shape": list(shape), "dtype": "float32"} for key, shape in OBS_SHAPES.items()
    }
    graph = {
        "instruction_tokens": _lookup_fields(tmp_path, **wiring),
        "second_tokens": _lookup_fields(tmp_path, **second),
    }
    with pytest.raises(
        ValueError,
        match=rf"'second_tokens' \(InstructionTokensBlock\).*{VOCABULARY_DIGEST_KEY}"
        r".*'instruction_tokens'.*at most one block may",
    ):
        ComposedPolicy({"obs_specs": obs_specs, "graph": graph})


@pytest.mark.parametrize(
    ("shipped", "seen"),
    [
        (torch.full((2, 1), DIGEST, dtype=torch.float32), r"torch\.float32 \(2, 1\)"),
        (torch.full((2, 1), DIGEST, dtype=torch.float64), r"torch\.float64 \(2, 1\)"),
        (torch.full((2,), DIGEST), r"torch\.int64 \(2,\)"),
    ],
)
def test_rollout_refuses_a_vocabulary_digest_of_another_dtype_or_shape(
    tmp_path: Path, table: tuple[torch.Tensor, torch.Tensor], shipped: torch.Tensor, seen: str
) -> None:
    with pytest.raises(
        ValueError,
        match=rf"{VOCABULARY_DIGEST_KEY} is {seen}, not torch\.int64 \(num_envs, 1\)",
    ):
        RolloutPolicy(policy=_policy(tmp_path)).observe_step(
            {"aux_info": {VOCABULARY_DIGEST_KEY: shipped}}
        )
