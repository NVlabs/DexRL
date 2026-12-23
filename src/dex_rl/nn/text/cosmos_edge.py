"""The Cosmos 3 Edge text backbone as a frozen encoder of instructions into token features."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from transformers.configuration_utils import PretrainedConfig


class CosmosEdgeInstructionEncoder(nn.Module):
    """Cosmos 3 Edge's text backbone, without its vision, generation or vocabulary heads.

    Called on instructions it returns their final hidden states (V, max_tokens, D) float32
    and their padding (V, max_tokens) bool, True where an instruction has no token. The
    encoder is frozen; a trainable projection belongs in the policy that reads the features.
    """

    def __init__(
        self,
        checkpoint: str,
        *,
        revision: str,
        max_tokens: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """
        Args:
            checkpoint: The Hub id of a Cosmos 3 Edge checkpoint.
            revision: The checkpoint's pinned revision.
            max_tokens: The token capacity; an instruction beyond it is refused.
            batch_size: Instructions encoded per forward pass.
            device: Where the backbone runs.
            dtype: The backbone's weight and autocast dtype.
        """
        from transformers import AutoConfig, AutoTokenizer

        super().__init__()
        if max_tokens <= 0 or batch_size <= 0:
            raise ValueError(
                f"max_tokens and batch_size must be positive, got {max_tokens} and {batch_size}"
            )
        config = AutoConfig.from_pretrained(checkpoint, revision=revision)
        if config.model_type != "cosmos3_edge":
            raise ValueError(
                f"{checkpoint} is a {config.model_type!r} checkpoint, not a cosmos3_edge one"
            )
        if max_tokens > config.text_config.max_position_embeddings:
            raise ValueError(
                f"max_tokens {max_tokens} exceeds the context window of {checkpoint}, "
                f"{config.text_config.max_position_embeddings}"
            )
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype
        self.embedding_dim: int = config.text_config.hidden_size
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
        self.model = _load_text_backbone(checkpoint, revision, config, device, dtype)
        self.model.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, instructions: tuple[str, ...]) -> tuple[Tensor, Tensor]:
        if not instructions or any(not text.strip() for text in instructions):
            raise ValueError("every instruction must be nonempty")
        encoded = self.tokenizer(
            list(instructions),
            padding="max_length",
            max_length=self.max_tokens,
            truncation=False,
            return_tensors=None,
        )
        longest = max(len(tokens) for tokens in encoded["input_ids"])
        if longest > self.max_tokens:
            raise ValueError(
                f"an instruction has {longest} tokens, beyond the capacity of {self.max_tokens}"
            )
        ids = torch.tensor(encoded["input_ids"], device=self.device)
        mask = torch.tensor(encoded["attention_mask"], device=self.device)
        features = torch.empty(
            len(instructions), self.max_tokens, self.embedding_dim, device=self.device
        )
        with torch.autocast(self.device.type, dtype=self.dtype):
            for start in range(0, len(instructions), self.batch_size):
                rows = slice(start, start + self.batch_size)
                output = self.model(input_ids=ids[rows], attention_mask=mask[rows], use_cache=False)
                features[rows] = output.last_hidden_state.float()
        return features, ~mask.bool()


def _load_text_backbone(
    checkpoint: str,
    revision: str,
    config: PretrainedConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    """Load the checkpoint's language model alone, through its composite conversion mapping.

    Raises:
        ValueError: The checkpoint lacks a text weight, or holds a weight that is neither
            the text model's nor one of the heads left out.
    """
    from transformers import Cosmos3EdgeTextModel
    from transformers.conversion_mapping import (
        get_checkpoint_conversion_mapping,
        register_checkpoint_conversion_mapping,
    )
    from transformers.models.cosmos3_edge.modeling_cosmos3_edge import Cosmos3EdgePreTrainedModel

    class CosmosEdgeTextBackbone(Cosmos3EdgePreTrainedModel):
        """The composite model's language model, so no vision weight is allocated."""

        def __init__(self, config: PretrainedConfig) -> None:
            super().__init__(config)
            self.language_model = Cosmos3EdgeTextModel(config.text_config)
            self.post_init()

    # transformers renames a checkpoint's keys by its model type's conversion mapping, which
    # it withholds from a class defined outside the library unless one is registered under
    # that class's name: this gives the backbone the composite model's. The registry is the
    # process's, and every call defines the class anew under the one name, so the entry is
    # overwritten with the same mapping.
    register_checkpoint_conversion_mapping(
        CosmosEdgeTextBackbone.__name__,
        get_checkpoint_conversion_mapping("cosmos3_edge"),
        overwrite=True,
    )
    model, info = CosmosEdgeTextBackbone.from_pretrained(
        checkpoint,
        revision=revision,
        config=config,
        dtype=dtype,
        device_map={"": str(device)},
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    unexpected = [
        key
        for key in info["unexpected_keys"]
        if not key.startswith(("model.visual.", "model.projector.", "lm_head."))
    ]
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"] or unexpected:
        raise ValueError(f"{checkpoint} does not hold complete Cosmos 3 Edge text weights: {info}")
    return model.language_model
