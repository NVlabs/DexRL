"""A run's instructions as a frozen text encoder's token features, encoded once.

A run can give only a finite, known set of instructions. They are encoded once and cached on
disk, so training loads a small table and no language model. An env's observation carries
its instruction's row of that table, not the features, so what a rollout stores does not
grow with the instructions' length.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

# Under this name an env's step info carries the digest of the vocabulary its instruction
# indices count, as int64 (num_envs, 1).
VOCABULARY_DIGEST_KEY = "instruction_vocabulary_digest"

# An observation carries an instruction's place in the vocabulary as this many binary
# digits, each 0.0 or 1.0: a policy is handed its observations as floats clipped to a few
# units, which a place written as one number would not survive. The digits must reach the
# decode as the env wrote them, so a policy never normalizes the code: the block that
# decodes it declares the input and ``ComposedPolicy`` refuses a normalizer that tracks it.
INSTRUCTION_CODE_BITS = 16

# Named in the cache key: a change to what a table holds must miss old tables.
TABLE_RECIPE = "token-features/real-columns/bfloat16/v1"
ENCODER_BATCH_SIZE = 32

InstructionEncoder = Callable[[tuple[str, ...]], tuple[Tensor, Tensor]]
"""Instructions to token features (V, T, D) and their padding (V, T), True where padded."""


def load_instruction_vocabulary(path: Path) -> tuple[str, ...]:
    """The instructions a run can give, in the order their indices count, from a JSON file
    holding them as one list of strings.

    Raises:
        ValueError: The file is not a nonempty list of distinct nonempty strings, or lists
            more than ``INSTRUCTION_CODE_BITS`` binary digits can count.
    """
    instructions = json.loads(path.read_text())
    if (
        not isinstance(instructions, list)
        or not instructions
        or not all(isinstance(text, str) and text.strip() for text in instructions)
        or len(set(instructions)) != len(instructions)
    ):
        raise ValueError(f"{path} must hold one nonempty list of distinct nonempty instructions")
    if len(instructions) > 2**INSTRUCTION_CODE_BITS:
        raise ValueError(
            f"{path} lists {len(instructions)} instructions, more than an instruction code of "
            f"{INSTRUCTION_CODE_BITS} bits counts"
        )
    return tuple(instructions)


def vocabulary_digest(instructions: tuple[str, ...]) -> int:
    """A number that two vocabularies share only if they list the same instructions in the
    same order: what an index into one means in the other. It fits a signed 64-bit integer."""
    digest = hashlib.sha256(json.dumps(instructions).encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def encode_instruction_index(index: Tensor) -> Tensor:
    """Places in the vocabulary as binary digits, least significant first.

    Args:
        index: Places below ``2 ** INSTRUCTION_CODE_BITS``, int64, shape (...).

    Returns:
        (..., INSTRUCTION_CODE_BITS) float32 of 0.0 and 1.0.
    """
    digits = torch.arange(INSTRUCTION_CODE_BITS, device=index.device)
    return ((index[..., None] >> digits) & 1).float()


def decode_instruction_code(code: Tensor) -> Tensor:
    """The places :func:`encode_instruction_index` wrote: (..., INSTRUCTION_CODE_BITS) of
    0.0 and 1.0 to int64 (...). A code that is not exactly those digits, as a normalized
    one is not, reads as another place."""
    weights = 1 << torch.arange(INSTRUCTION_CODE_BITS, device=code.device)
    return ((code > 0.5).long() * weights).sum(dim=-1)


def cosmos_edge_encoder(
    checkpoint: str, revision: str, max_tokens: int, device: torch.device | str
) -> InstructionEncoder:
    """The Cosmos 3 Edge text backbone at a pinned revision, in bfloat16 on ``device``."""
    from dex_rl.nn.text.cosmos_edge import CosmosEdgeInstructionEncoder

    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        # A CUDA device without an index is the process's current one to a tensor and the
        # first one to the checkpoint's loader. A distributed rank's current device is its
        # own, so the encoder is told which.
        device = torch.device("cuda", torch.cuda.current_device())
    return CosmosEdgeInstructionEncoder(
        checkpoint,
        revision=revision,
        max_tokens=max_tokens,
        batch_size=ENCODER_BATCH_SIZE,
        device=device,
        dtype=torch.bfloat16,
    )


def instruction_table_path(
    cache_dir: str | Path,
    instructions: tuple[str, ...],
    *,
    checkpoint: str,
    revision: str,
    max_tokens: int,
) -> Path:
    """Where the table of these instructions under this encoder is cached."""
    key = json.dumps(
        {
            "instructions": instructions,
            "checkpoint": checkpoint,
            "revision": revision,
            "max_tokens": max_tokens,
            "recipe": TABLE_RECIPE,
        },
        sort_keys=True,
    )
    return Path(cache_dir).expanduser() / f"{hashlib.sha256(key.encode()).hexdigest()}.pt"


def load_instruction_tokens(
    instructions: tuple[str, ...],
    *,
    checkpoint: str,
    revision: str,
    max_tokens: int,
    cache_dir: str | Path,
    device: torch.device | str,
    make_encoder: Callable[[str, str, int, torch.device | str], InstructionEncoder] = (
        cosmos_edge_encoder
    ),
) -> tuple[Tensor, Tensor]:
    """The instructions' token features, from the cache or encoded now and cached.

    The table keeps the token positions at which some instruction has a real token: the
    encoder pads every instruction to ``max_tokens``, and a position that is padding in all
    of them tells a reader nothing. A cached table is returned without building the encoder.

    Args:
        instructions: Every instruction, in the table's row order.
        checkpoint: The text encoder's checkpoint.
        revision: The checkpoint's pinned revision.
        max_tokens: The encoder's token capacity; an instruction beyond it is refused.
        cache_dir: Where tables are kept.
        device: Where the encoder runs when a table is not cached.
        make_encoder: Builds the encoder from (checkpoint, revision, max_tokens, device).

    Returns:
        On the CPU, the encoder's final features (len(instructions), L, D) in bfloat16 and
        their padding (len(instructions), L), True where a row's token is padding.
    """
    from filelock import FileLock

    if not instructions:
        raise ValueError("there are no instructions to encode")
    path = instruction_table_path(
        cache_dir, instructions, checkpoint=checkpoint, revision=revision, max_tokens=max_tokens
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    # The ranks of a distributed run start together: one encodes and the others wait for
    # its table, so the language model is loaded once.
    with FileLock(f"{path}.lock"):
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            return saved["features"], saved["padding"]
        encoder = make_encoder(checkpoint, revision, max_tokens, device)
        with torch.no_grad():
            features, padding = encoder(instructions)
        real = ~padding.all(dim=0)
        features = features[:, real].to(device="cpu", dtype=torch.bfloat16)
        padding = padding[:, real].cpu()
        # The language model's memory goes back to the simulator and the policy.
        del encoder
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        if not torch.isfinite(features.float()).all():
            raise ValueError(f"the instruction features from {checkpoint} are not finite")
        if padding.all(dim=1).any():
            raise ValueError(f"{checkpoint} gave an instruction no real token")
        # Written beside its final name and moved there, so an interrupted save leaves no
        # table for a later run to read.
        partial = path.with_name(f"{path.name}.partial")
        torch.save({"features": features, "padding": padding}, partial)
        partial.replace(path)
    return features, padding
