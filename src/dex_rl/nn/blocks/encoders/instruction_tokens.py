"""Each sample's instruction as a sequence of tokens, looked up in a table of the run's."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from dex_rl.nn.blocks.encoders.base import EncoderBlock
from dex_rl.nn.text.instruction_table import (
    INSTRUCTION_CODE_BITS,
    VOCABULARY_DIGEST_KEY,
    decode_instruction_code,
    load_instruction_tokens,
    load_instruction_vocabulary,
    vocabulary_digest,
)
from neural_blocks import BlockConfig, register_block
from neural_blocks.utils.yaml_load import resolve_path


@dataclass
class InstructionTokensConfig(BlockConfig):
    """Config for :class:`InstructionTokensBlock`."""

    # The instructions the env can give, in the order its indices count: a JSON list of
    # strings at ``pkg:<package>/<relpath>`` or an absolute path.
    instructions_path: str
    # The frozen text encoder, at a pinned revision so cached features stay one model's.
    encoder_checkpoint: str
    encoder_revision: str
    max_tokens: int  # the encoder's token capacity; an instruction beyond it is refused
    language_dim: int  # the encoder's feature width
    cache_dir: str  # where the instructions' features are kept
    encoding_device: str  # where the encoder runs when the features are not cached
    width: int  # the width the tokens are projected to


@register_block
class InstructionTokensBlock(EncoderBlock):
    """Each sample's instruction as a sequence of tokens, from its place in the vocabulary.

    The block holds a frozen text encoder's features of every instruction the env can give
    and projects them to ``width``. The projection runs on the table, whose size is the
    vocabulary's, and each sample then takes its instruction's projected row, so no cost
    grows with the batch at the encoder's width.

    Input: ``code`` (B, [T,] INSTRUCTION_CODE_BITS), the place in binary as the env
    observes it: each digit exactly 0.0 or 1.0, so the code is never normalized. Outputs:
    ``tokens`` (B, [T,] L, width) and ``padding`` (B, [T,] L) bool, True where an
    instruction shorter than the longest has no token; L is the longest instruction's token
    count.

    The buffer ``vocabulary_id`` is the digest of the vocabulary the rows are
    (:func:`dex_rl.nn.text.instruction_table.vocabulary_digest`), which an env's instruction
    indices must count for this block to read them. It is saved with the features, so a
    checkpoint tells which vocabulary its rows are; one that holds the rows of another
    vocabulary, or rows without it, is refused.
    """

    config_cls = InstructionTokensConfig
    #: input NAMES read as the env wrote them (ComposedPolicy maps them to bus keys and
    #: refuses an observation normalizer that tracks one)
    unnormalized_inputs = ("code",)
    #: aux keys an env's first info must state, each equal to the named int64 buffer
    #: (ComposedPolicy collects them and a rollout policy refuses an env that states another)
    env_stated_buffers = {VOCABULARY_DIGEST_KEY: "vocabulary_id"}

    def __init__(self, cfg: InstructionTokensConfig) -> None:
        super().__init__(cfg)
        if not (cfg.instructions_path.startswith("pkg:") or cfg.instructions_path.startswith("/")):
            raise ValueError(
                "instructions_path must be an absolute path or pkg:<package>/<relpath>, got "
                f"{cfg.instructions_path!r}"
            )
        vocabulary = load_instruction_vocabulary(resolve_path(cfg.instructions_path))
        features, padding = load_instruction_tokens(
            vocabulary,
            checkpoint=cfg.encoder_checkpoint,
            revision=cfg.encoder_revision,
            max_tokens=cfg.max_tokens,
            cache_dir=cfg.cache_dir,
            device=cfg.encoding_device,
        )
        if features.shape[::2] != (len(vocabulary), cfg.language_dim):
            raise ValueError(
                f"the instruction features of {cfg.encoder_checkpoint} are {tuple(features.shape)}, "
                f"not ({len(vocabulary)}, L, {cfg.language_dim}) as the config states"
            )
        self.register_buffer("features", features)
        self.register_buffer("padding", padding)
        self.register_buffer("vocabulary_id", torch.tensor(vocabulary_digest(vocabulary)))
        self.projection = nn.Linear(cfg.language_dim, cfg.width)

    def _load_from_state_dict(
        self, state_dict: dict[str, Tensor], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        saved = state_dict.get(prefix + "vocabulary_id")
        if saved is None:
            # Rows without their digest could be any vocabulary's, and a non-strict load
            # would pass them off as this block's.
            rows = [name for name in ("features", "padding") if prefix + name in state_dict]
            if rows:
                raise ValueError(
                    f"{type(self).__name__}: the checkpoint holds {prefix}{rows[0]} without "
                    f"{prefix}vocabulary_id, which tells which vocabulary its rows are"
                )
        elif int(saved) != int(self.vocabulary_id):
            raise ValueError(
                f"the checkpoint's {prefix}features are another vocabulary's than the "
                f"{self.features.shape[0]} instructions of {self.cfg.instructions_path}"
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _forward_impl(self, code: Tensor) -> dict[str, Tensor]:
        if code.shape[-1] != INSTRUCTION_CODE_BITS:
            raise ValueError(f"code is {tuple(code.shape)}, not (B, [T,] {INSTRUCTION_CODE_BITS})")
        leading = code.shape[:-1]
        features = self.features
        if not torch.is_autocast_enabled(features.device.type):
            features = features.to(self.projection.weight.dtype)
        # index_select refuses a place past the vocabulary's end.
        rows = decode_instruction_code(code).reshape(-1)
        tokens = self.projection(features).index_select(0, rows)
        padding = self.padding.index_select(0, rows)
        return {
            "tokens": tokens.reshape(*leading, *tokens.shape[1:]),
            "padding": padding.reshape(*leading, padding.shape[1]),
        }
