"""Tests for the instructions' token table: what it keeps and its cache."""

import json
from pathlib import Path

import pytest
import torch

from dex_rl.config_data import config_root
from dex_rl.nn.text.instruction_table import (
    INSTRUCTION_CODE_BITS,
    cosmos_edge_encoder,
    decode_instruction_code,
    encode_instruction_index,
    instruction_table_path,
    load_instruction_tokens,
    load_instruction_vocabulary,
    vocabulary_digest,
)
from dex_rl.utils.running_norm import RunningNormDict
from neural_blocks.utils.yaml_load import load_yaml

INSTRUCTIONS = ("Pick up the bowl.", "Pick up the cup.", "Pick up the horse.")
ENCODER = {"checkpoint": "test/encoder", "revision": "abc123", "max_tokens": 6}


class _CountingEncoder:
    """A stand-in text encoder. Instruction v has v + 1 real tokens, padded on the left as
    a decoder's tokenizer pads; token t of instruction v has features 10 v + t in every
    entry. Counts how often it is built."""

    built = 0

    def __init__(self, checkpoint: str, revision: str, max_tokens: int, device: str) -> None:
        type(self).built += 1
        self.max_tokens = max_tokens

    def __call__(self, instructions: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        rows, tokens = len(instructions), self.max_tokens
        values = 10.0 * torch.arange(rows)[:, None] + torch.arange(tokens)[None, :]
        features = values[..., None] * torch.ones(3)
        padding = torch.arange(tokens)[None, :] < tokens - 1 - torch.arange(rows)[:, None]
        return features, padding


def _load(cache_dir: Path, instructions: tuple[str, ...] = INSTRUCTIONS, **overrides: object):
    return load_instruction_tokens(
        instructions,
        **{**ENCODER, **overrides},
        cache_dir=cache_dir,
        device="cpu",
        make_encoder=_CountingEncoder,
    )


def test_table_keeps_the_positions_some_instruction_fills(tmp_path: Path) -> None:
    features, padding = _load(tmp_path)

    # The longest instruction has three real tokens, the last three of the encoder's six.
    assert features.shape == (3, 3, 3) and features.dtype == torch.bfloat16
    assert padding.tolist() == [[True, True, False], [True, False, False], [False] * 3]
    expected = 10.0 * torch.arange(3)[:, None] + torch.arange(3, 6)[None, :]
    torch.testing.assert_close(features[..., 0].float(), expected)


def test_table_is_encoded_once_and_then_read_from_the_cache(tmp_path: Path) -> None:
    _CountingEncoder.built = 0

    first = _load(tmp_path)
    second = _load(tmp_path)

    assert _CountingEncoder.built == 1
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert second[0].dtype == torch.bfloat16 and second[1].dtype == torch.bool


def test_another_encoder_or_instruction_set_misses_the_cache(tmp_path: Path) -> None:
    _CountingEncoder.built = 0
    _load(tmp_path)

    _load(tmp_path, revision="def456")
    _load(tmp_path, INSTRUCTIONS[:2])
    _load(tmp_path, max_tokens=7)

    assert _CountingEncoder.built == 4
    paths = {
        instruction_table_path(tmp_path, INSTRUCTIONS, **ENCODER),
        instruction_table_path(tmp_path, INSTRUCTIONS, **{**ENCODER, "revision": "def456"}),
        instruction_table_path(tmp_path, INSTRUCTIONS[:2], **ENCODER),
        instruction_table_path(tmp_path, INSTRUCTIONS, **{**ENCODER, "max_tokens": 7}),
    }
    assert len(paths) == 4 and all(path.exists() for path in paths)


@pytest.mark.parametrize(
    ("device", "expected"), [("cuda", "cuda:2"), ("cuda:1", "cuda:1"), ("cpu", "cpu")]
)
def test_cosmos_encoder_is_built_on_the_ranks_own_device(
    monkeypatch: pytest.MonkeyPatch, device: str, expected: str
) -> None:
    built = {}

    def encoder(checkpoint: str, **arguments: object) -> None:
        built.update(arguments)

    # A distributed rank's current device is its own, here the third GPU.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr("dex_rl.nn.text.cosmos_edge.CosmosEdgeInstructionEncoder", encoder)

    cosmos_edge_encoder("test/encoder", "abc123", 6, device)

    # The checkpoint's loader reads an index-less "cuda" as the first GPU and a tensor as the
    # current one, so the encoder is given the device with its index.
    assert built["device"] == torch.device(expected)


def test_no_instructions_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no instructions to encode"):
        _load(tmp_path, ())


def test_vocabulary_is_the_files_instructions_in_its_order(tmp_path: Path) -> None:
    path = tmp_path / "instructions.json"
    path.write_text(json.dumps(INSTRUCTIONS))

    assert load_instruction_vocabulary(path) == INSTRUCTIONS


@pytest.mark.parametrize(
    "content",
    [
        [],
        {"instructions": list(INSTRUCTIONS)},
        ["Pick up the bowl.", ""],
        ["Pick up the bowl.", 3],
        ["Pick up the bowl.", "Pick up the bowl."],
    ],
)
def test_a_file_that_is_not_a_list_of_distinct_instructions_is_refused(
    tmp_path: Path, content: object
) -> None:
    path = tmp_path / "instructions.json"
    path.write_text(json.dumps(content))

    with pytest.raises(ValueError, match="one nonempty list of distinct nonempty instructions"):
        load_instruction_vocabulary(path)


def test_more_instructions_than_a_code_counts_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "instructions.json"
    path.write_text(json.dumps([f"Pick up object {index}." for index in range(2**16 + 1)]))

    with pytest.raises(ValueError, match="more than an instruction code of 16 bits counts"):
        load_instruction_vocabulary(path)


def test_digest_tells_apart_vocabularies_that_count_differently() -> None:
    digest = vocabulary_digest(INSTRUCTIONS)

    assert digest == vocabulary_digest(tuple(INSTRUCTIONS))
    assert digest != vocabulary_digest(INSTRUCTIONS[::-1])
    assert digest != vocabulary_digest(INSTRUCTIONS[:2])
    # A checkpoint keeps it in an int64 buffer.
    assert 0 <= digest < 2**63


def test_an_index_survives_its_code() -> None:
    index = torch.tensor([[0, 1, 2], [255, 256, 2**16 - 1]])

    code = encode_instruction_index(index)

    assert code.shape == (2, 3, INSTRUCTION_CODE_BITS) and code.dtype == torch.float32
    assert set(code.unique().tolist()) == {0.0, 1.0}
    assert torch.equal(decode_instruction_code(code), index)


def test_a_normalized_code_names_another_instruction() -> None:
    """The decode reads the digits the env wrote and no others, which is why a policy
    refuses to normalize the code (``tests/test_vision_language_fusion.py``)."""
    index = torch.tensor([1] * 9 + [0])
    code = encode_instruction_index(index)
    normalizer = RunningNormDict({"instruction_code": (INSTRUCTION_CODE_BITS,)}, clip=5.0)
    normalizer.update({"instruction_code": code})
    normalizer.eval()

    whitened = normalizer({"instruction_code": code})["instruction_code"]

    # The digit set in nine rows of ten arrives below the half it is read by.
    assert 0.0 < whitened[0, 0] < 0.5
    assert decode_instruction_code(whitened).tolist() == [0] * 10


def test_cosmos_tells_instructions_apart() -> None:
    """A few instructions through the preset's encoder, from the local model cache."""
    try_to_load_from_cache = pytest.importorskip("huggingface_hub").try_to_load_from_cache

    lookup = load_yaml(str(config_root() / "blocks/encoders/instruction_tokens.yaml"))
    checkpoint, revision = lookup["encoder_checkpoint"], lookup["encoder_revision"]
    cached = try_to_load_from_cache(checkpoint, "config.json", revision=revision)
    if not isinstance(cached, str):
        pytest.skip(f"{checkpoint} at {revision} is not in the local model cache")
    if not torch.cuda.is_available():
        pytest.skip("encoding the instructions needs a GPU")

    features, padding = load_instruction_tokens(
        INSTRUCTIONS,
        checkpoint=checkpoint,
        revision=revision,
        max_tokens=lookup["max_tokens"],
        cache_dir=lookup["cache_dir"],
        device="cuda:0",
    )

    assert features.shape[0] == len(INSTRUCTIONS) == padding.shape[0]
    assert features.shape[2] == lookup["language_dim"]
    # "Pick up the X." is a handful of tokens, far fewer than the encoder's capacity.
    assert 4 <= features.shape[1] < 32
    assert torch.isfinite(features.float()).all()
    # Every pair of instructions differs at some real token.
    real = (~padding)[..., None]
    flat = (features.float() * real).flatten(1)
    assert torch.cdist(flat, flat).fill_diagonal_(float("inf")).min() > 0.0
