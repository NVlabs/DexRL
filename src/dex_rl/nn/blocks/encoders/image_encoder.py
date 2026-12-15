"""ImageEncoderBlock — N image streams → one token sequence per view.

A shared backbone (ResNet18) tokenizes every view; a 1x1 Conv downproject and an
adaptive pool give ``(B, TOKENS_PER_VIEW, embed_dim)`` per view whatever the
resolution. Every view wired into one block must share one ``(C, H, W)``: the views
are concatenated on the batch dim for a single backbone call, so train-time batch
statistics and the eval-time running estimates are computed over the same mixture of
views. A single view passes straight through without the concatenation. Unequal sizes
raise when the policy is built; views of different sizes take one encoder node each
(own weights and BatchNorm statistics per view), wired to the same fusion block.

``freeze: true`` freezes parameters only; on its own that is permanent, and an
``algo_cfg.warmup`` schedule unfreezes the block at its update. BatchNorm running
statistics keep updating unless ``bn_running_stats`` says otherwise: ``frozen`` pins
them for good (the affine parameters still train), ``follow_freeze`` pins them only
while the block's parameters are frozen and lets them follow the enclosing module's
mode after an unfreeze; it needs ``freeze: true``, since the pin is read from the live
``requires_grad`` state and a block frozen only by a later freeze pass would be pinned
on the learner's module but not on a copy of the policy taken before that pass.
``frozen`` is also valid with ``pretrained: false`` when the
running statistics are restored from a checkpoint; with neither, BatchNorm normalizes
by its initial statistics (mean 0, variance 1).

Why the modes exist: ResNet18 carries 20 BatchNorm2d layers. In train mode they
normalize with BATCH statistics and mutate their running statistics on every forward,
even with ``requires_grad`` False, so a rollout batch (N envs) and a learner minibatch
see different functions and the statistics drift under a "frozen" backbone. For
on-policy training the rollout and the learner must run the same function:
``follow_freeze`` gives that to a frozen backbone, ``frozen`` to a fine-tuned one.

Typical graph wiring::

    img_left + img_wrist
         |
    ImageEncoderBlock      inputs: [img_left, img_wrist]
         |  outputs: [left_tokens, wrist_tokens]   (B, TOKENS_PER_VIEW, embed_dim) each
    MultiviewFusionBlock            # in fusion/multiview.py
         |  (B, output_dim)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from dex_rl.nn.blocks.encoders.base import EncoderBlock
from neural_blocks import BlockConfig, register_block
from neural_blocks.core.block import KeySpec

#: ``update``: BatchNorm follows the enclosing module's mode (the long-standing behaviour).
#: ``frozen``: running statistics pinned for good (affine parameters still train).
#: ``follow_freeze``: pinned while the block's parameters are frozen, following the
#: enclosing module's mode after an unfreeze (on-policy parity for a frozen backbone);
#: needs ``freeze: true``.
BN_RUNNING_STATS = ("update", "frozen", "follow_freeze")

# Spatial pool size: each view → 8×16 = 128 tokens, independent of its resolution.
_POOL_H, _POOL_W = 8, 16
TOKENS_PER_VIEW = _POOL_H * _POOL_W


# ---------------------------------------------------------------------------
# ResNet18 (pure torch.nn — no torchvision dependency)
# Isaac Sim containers bundle a broken torchvision whose
# _meta_registrations is incompatible with the bundled torch.
# ---------------------------------------------------------------------------

_RESNET18_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_c, out_c, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return F.relu(out + identity, inplace=True)


class _ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)

    @staticmethod
    def _make_layer(in_c, out_c, blocks, stride=1):
        downsample = None
        if stride != 1 or in_c != out_c:
            downsample = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        layers = [_BasicBlock(in_c, out_c, stride, downsample)]
        for _ in range(1, blocks):
            layers.append(_BasicBlock(out_c, out_c))
        return nn.Sequential(*layers)

    def _stem(self, x: Tensor) -> Tensor:
        return self.maxpool(self.relu(self.bn1(self.conv1(x))))

    def features(self, x: Tensor) -> Tensor:
        """Run up to layer4, skipping avgpool and fc."""
        for stage in (self._stem, self.layer1, self.layer2, self.layer3, self.layer4):
            x = stage(x)
        return x


def _make_resnet18(pretrained: bool = True) -> _ResNet18:
    model = _ResNet18()
    if pretrained:
        state = torch.hub.load_state_dict_from_url(
            _RESNET18_URL, map_location="cpu", check_hash=True
        )
        model.load_state_dict(state, strict=False)
    return model


# The one place a backbone is added: name → builder(pretrained) returning a module
# with ``features(x) -> (N, 512, h, w)``. ``MODELS`` (the validated set) derives from it.
_BACKBONE_BUILDERS = {"resnet18": _make_resnet18}
MODELS = tuple(_BACKBONE_BUILDERS)


# ---------------------------------------------------------------------------
# Shared helpers (also used by MultiviewFusionBlock)
# ---------------------------------------------------------------------------


def require_view_keys(spec: KeySpec, label: str) -> list[str]:
    """Return ``spec`` as the list of bus keys an image block reads or writes.

    Raises:
        ValueError: ``spec`` is not a non-empty list (dict wiring belongs to the
            single-role blocks; image blocks take one key per view, in order).
    """
    if not isinstance(spec, list) or not spec:
        raise ValueError(
            f"{label} must be a non-empty list of bus keys, one per view in order; got {spec!r}"
        )
    return list(spec)


def view_batch_dims(
    tensors: Sequence[Tensor], keys: Sequence[str], sample_rank: int
) -> tuple[int, ...]:
    """Leading ``(B,)`` or ``(B, T)`` dims shared by every view.

    Each tensor is ``(*lead, *sample)`` with ``len(sample) == sample_rank`` — images
    ``(C, H, W)`` or token sequences ``(tokens, D)``. The views must agree on the
    leading dims; their sample dims may differ.

    Raises:
        ValueError: A view has an unexpected rank, or the views disagree on the
            leading dims.
    """
    leads = []
    for key, t in zip(keys, tensors):
        if t.dim() not in (sample_rank + 1, sample_rank + 2):
            raise ValueError(
                f"{key!r} must be (B, ...) or (B, T, ...) with {sample_rank} sample dims, "
                f"got shape {tuple(t.shape)}"
            )
        leads.append(tuple(t.shape[: t.dim() - sample_rank]))
    if any(lead != leads[0] for lead in leads):
        described = ", ".join(f"{k} {tuple(t.shape)}" for k, t in zip(keys, tensors))
        raise ValueError(f"views must share their leading (B) or (B, T) dims; got {described}")
    return leads[0]


def legacy_two_view_wiring(spec: KeySpec, names: tuple[str, str], label: str) -> list[str]:
    """Translate the stereo blocks' dict wiring to the list form.

    ``{left: img_left, right: img_right}`` becomes ``[img_left, img_right]`` by ROLE
    NAME, never by dict order: dict wiring bound by parameter name, so any key order
    was valid and the view order must be preserved for existing checkpoints
    (positional embeddings and the cross mask are position-indexed). A list passes
    through unchanged. Serves the run snapshots written against the stereo names.

    Raises:
        ValueError: A dict whose keys are not exactly ``names``.
    """
    if isinstance(spec, list):
        return list(spec)
    if isinstance(spec, dict) and set(spec) == set(names):
        return [spec[name] for name in names]
    raise ValueError(f"{label} must be a list or a dict with keys {names}; got {spec!r}")


# ---------------------------------------------------------------------------
# ImageEncoderBlock
# ---------------------------------------------------------------------------


class _ImageEncoder(nn.Module):
    """Backbone + downproject: one image batch → ``(N, TOKENS_PER_VIEW, embed_dim)``."""

    def __init__(
        self,
        model: str,
        embed_dim: int,
        pretrained: bool,
    ) -> None:
        super().__init__()
        self.backbone = _BACKBONE_BUILDERS[model](pretrained)
        self.downproject = nn.Sequential(
            nn.Conv2d(512, embed_dim, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((_POOL_H, _POOL_W)),
        )
        self.register_buffer("_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images: Tensor) -> Tensor:
        x = (images - self._mean) / self._std
        x = self.downproject(self.backbone.features(x))
        return x.flatten(2).transpose(1, 2)


@dataclass
class ImageEncoderConfig(BlockConfig):
    """Config for :class:`ImageEncoderBlock`.

    ``model`` and ``bn_running_stats`` come from the preset
    (``configs/blocks/encoders/image_encoder.yaml``), the single source of their defaults.
    """

    model: str
    embed_dim: int
    bn_running_stats: str
    pretrained: bool = True


@register_block
class ImageEncoderBlock(EncoderBlock):
    """Shared-backbone image encoder: N views → N token sequences (see module docstring).

    Bus contract:
        inputs:  ``[<img_key>, ...]`` one per view, in view order
        outputs: ``[<tokens_key>, ...]`` same length and order

    Output shape per view: ``(B, TOKENS_PER_VIEW, embed_dim)`` in step mode or
    ``(B, T, TOKENS_PER_VIEW, embed_dim)`` in BPTT sequence mode. ``freeze: true``
    freezes the parameters; on its own that is permanent, and an
    ``algo_cfg.warmup: {<node>: N}`` schedule unfreezes the block at update ``N``.
    """

    config_cls = ImageEncoderConfig

    def __init__(self, cfg: ImageEncoderConfig) -> None:
        super().__init__(cfg)
        if cfg.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {cfg.model!r}")
        if cfg.bn_running_stats not in BN_RUNNING_STATS:
            raise ValueError(
                f"bn_running_stats must be one of {BN_RUNNING_STATS}, got {cfg.bn_running_stats!r}"
            )
        self._view_keys = require_view_keys(cfg.inputs, "inputs")
        token_keys = require_view_keys(cfg.outputs, "outputs")
        if len(token_keys) != len(self._view_keys):
            raise ValueError(
                f"inputs and outputs must name the same number of views; got "
                f"{len(self._view_keys)} inputs {self._view_keys} and {len(token_keys)} outputs "
                f"{token_keys}"
            )
        for label, spec in (
            ("predict_inputs", cfg.predict_inputs),
            ("predict_outputs", cfg.predict_outputs),
        ):
            if spec is not None and len(require_view_keys(spec, label)) != len(self._view_keys):
                raise ValueError(
                    f"{label} must name one key per view ({len(self._view_keys)}); got {spec!r}"
                )
        if cfg.bn_running_stats == "follow_freeze" and not cfg.freeze:
            # The pin follows the live requires_grad state. A block frozen only by a later freeze
            # pass (algo_cfg.warmup) is pinned on the learner's module but not on a copy of the
            # policy taken before that pass, which keeps BatchNorm in train mode.
            raise ValueError(
                "bn_running_stats: follow_freeze needs freeze: true (the block frozen by its own "
                "config, which an algo_cfg.warmup schedule unfreezes at its update); got freeze: false"
            )
        self._encoder = _ImageEncoder(cfg.model, cfg.embed_dim, cfg.pretrained)
        # nn.Module starts in training mode by attribute; apply the BatchNorm policy now
        # so it holds on the learner path, where nothing calls train() after construction.
        self.train(self.training)

    # -- BatchNorm mode policy (bn_running_stats) ------------------------------------
    # The rule is re-evaluated on every train() call and by freeze()/unfreeze(). The
    # framework's freeze pass (algo_cfg.warmup) flips requires_grad directly and calls
    # block.train(block.training) afterwards, so both paths reach it.
    def _sync_backbone_mode(self) -> None:
        mode = self.cfg.bn_running_stats
        if mode == "follow_freeze" and self.is_frozen:
            self._encoder.eval()
            return
        self._encoder.train(self.training)
        if mode == "frozen":
            for module in self._encoder.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()

    def train(self, mode: bool = True) -> ImageEncoderBlock:
        """Set the training mode, then apply the BatchNorm policy (see the module docstring)."""
        super().train(mode)
        self._sync_backbone_mode()
        return self

    def freeze(self) -> None:
        super().freeze()
        self._sync_backbone_mode()

    def unfreeze(self) -> None:
        super().unfreeze()
        self._sync_backbone_mode()

    def _forward_impl(self, *views: Tensor) -> tuple[Tensor, ...]:
        lead = view_batch_dims(views, self._view_keys, sample_rank=3)
        folded = [view.reshape(-1, *view.shape[-3:]) for view in views]
        if len(folded) == 1:
            # One view feeds the backbone directly — torch.cat on a one-element
            # list would copy the image on every forward.
            tokens = self._encoder(folded[0])
            return (tokens.reshape(*lead, *tokens.shape[1:]),)
        shapes = [tuple(view.shape[-3:]) for view in folded]
        if any(shape != shapes[0] for shape in shapes):
            described = ", ".join(f"{k} {s}" for k, s in zip(self._view_keys, shapes))
            raise ValueError(
                "every view wired into one encoder must share one image shape (C, H, W); "
                f"got {described}. Letterbox the smaller view to the common size, or give "
                "each view its own encoder node wired to the same fusion block."
            )
        tokens = self._encoder(torch.cat(folded, dim=0))
        per_view = tokens.reshape(len(folded), -1, *tokens.shape[1:])
        return tuple(per_view[i].reshape(*lead, *per_view.shape[2:]) for i in range(len(folded)))
