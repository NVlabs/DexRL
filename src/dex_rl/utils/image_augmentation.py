"""GPU image augmentation for vision-based distillation.

Uses Warp GPU kernels for per-pixel color transforms (saturation, contrast,
brightness, hue) and motion blur convolution.  Falls back to PyTorch ops
when Warp is not available.

Background augmentation replaces image regions identified as background
(via depth-based masks from the environment) with random images from a
pool of natural images (VOC dataset).

Augmentation parameters are randomized per-environment and re-sampled
on episode reset.

Usage::

    aug = ImageAugmentation(
        num_envs=128, device="cuda",
        color_cfg={"aug_prob": 1.0, "saturation_range": [0.5, 1.5], ...},
        motion_blur_cfg={"aug_prob": 0.1, "kernel_sizes": [9, 11, 13, 15, 17]},
        background_cfg={"dir": "/abs/voc_resized", "aug_prob": 0.5, "max_pool": 500})
    obs = aug(obs, image_keys=["img_left", "img_right"],
              masks={"img_left": mask_l, "img_right": mask_r})
    aug.reset(done_env_ids)

Training configs declare the same three parts under ``embedding.augmentation``;
:func:`parse_image_augmentation_cfg` validates that block (presence and value
domains) and :meth:`ImageAugmentation.from_config` builds from its result.
"""

import glob
import math
import os
import random
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import numpy as np
import torch
from torch import Tensor

from dex_rl.utils.normalization import reject_unknown_keys, require_explicit
from neural_blocks.utils.yaml_load import resolve_path

try:
    import warp as wp

    _HAS_WARP = True
except ImportError:
    _HAS_WARP = False


# ---------------------------------------------------------------------------
# Warp GPU kernels
# ---------------------------------------------------------------------------

if _HAS_WARP:

    @wp.kernel
    def _wp_saturation(
        rgb: wp.array(dtype=float, ndim=4),
        gray: wp.array(dtype=float, ndim=3),
        saturation: wp.array(dtype=float, ndim=1),
        rgb_out: wp.array(dtype=float, ndim=4),
    ):
        b, y, x = wp.tid()
        s = saturation[b]
        g = gray[b, y, x]
        rgb_out[b, 0, y, x] = wp.clamp(g + s * (rgb[b, 0, y, x] - g), 0.0, 1.0)
        rgb_out[b, 1, y, x] = wp.clamp(g + s * (rgb[b, 1, y, x] - g), 0.0, 1.0)
        rgb_out[b, 2, y, x] = wp.clamp(g + s * (rgb[b, 2, y, x] - g), 0.0, 1.0)

    @wp.kernel
    def _wp_contrast(
        rgb: wp.array(dtype=float, ndim=4),
        avg_brightness: wp.array(dtype=float, ndim=1),
        contrast: wp.array(dtype=float, ndim=1),
        rgb_out: wp.array(dtype=float, ndim=4),
    ):
        b, y, x = wp.tid()
        c = contrast[b]
        avg = avg_brightness[b]
        rgb_out[b, 0, y, x] = wp.clamp(avg + c * (rgb[b, 0, y, x] - avg), 0.0, 1.0)
        rgb_out[b, 1, y, x] = wp.clamp(avg + c * (rgb[b, 1, y, x] - avg), 0.0, 1.0)
        rgb_out[b, 2, y, x] = wp.clamp(avg + c * (rgb[b, 2, y, x] - avg), 0.0, 1.0)

    @wp.kernel
    def _wp_brightness(
        rgb: wp.array(dtype=float, ndim=4),
        brightness: wp.array(dtype=float, ndim=1),
        rgb_out: wp.array(dtype=float, ndim=4),
    ):
        b, y, x = wp.tid()
        br = brightness[b]
        rgb_out[b, 0, y, x] = wp.clamp(rgb[b, 0, y, x] * br, 0.0, 1.0)
        rgb_out[b, 1, y, x] = wp.clamp(rgb[b, 1, y, x] * br, 0.0, 1.0)
        rgb_out[b, 2, y, x] = wp.clamp(rgb[b, 2, y, x] * br, 0.0, 1.0)

    @wp.kernel
    def _wp_hue_shift(
        h: wp.array(dtype=float, ndim=3),
        hue: wp.array(dtype=float, ndim=1),
        h_out: wp.array(dtype=float, ndim=3),
    ):
        b, y, x = wp.tid()
        val = h[b, y, x] + hue[b]
        if val >= 1.0:
            val = val - 1.0
        elif val < 0.0:
            val = val + 1.0
        h_out[b, y, x] = val

    @wp.kernel
    def _wp_conv2d(
        rgb: wp.array(dtype=float, ndim=4),
        kernel: wp.array(dtype=float, ndim=3),
        khalf: int,
        alpha: float,
        W: int,
        H: int,
        rgb_out: wp.array(dtype=float, ndim=4),
    ):
        b, y, x = wp.tid()
        sr = float(0.0)
        sg = float(0.0)
        sb = float(0.0)
        for ky in range(-khalf, khalf + 1):
            for kx in range(-khalf, khalf + 1):
                xi = wp.clamp(x + kx, 0, W - 1)
                yi = wp.clamp(y + ky, 0, H - 1)
                kv = kernel[0, ky + khalf, kx + khalf]
                sr = sr + float(rgb[b, 0, yi, xi]) * kv
                sg = sg + float(rgb[b, 1, yi, xi]) * kv
                sb = sb + float(rgb[b, 2, yi, xi]) * kv
        r0 = float(rgb[b, 0, y, x])
        g0 = float(rgb[b, 1, y, x])
        b0 = float(rgb[b, 2, y, x])
        rgb_out[b, 0, y, x] = alpha * wp.clamp(sr, 0.0, 1.0) + (1.0 - alpha) * r0
        rgb_out[b, 1, y, x] = alpha * wp.clamp(sg, 0.0, 1.0) + (1.0 - alpha) * g0
        rgb_out[b, 2, y, x] = alpha * wp.clamp(sb, 0.0, 1.0) + (1.0 - alpha) * b0


# ---------------------------------------------------------------------------
# HSV conversion (from torchvision internals)
# Copyright (c) Soumith Chintala 2016, All rights reserved.
# BSD-3-Clause; see licenses/torchvision/LICENSE and NOTICE for the retained terms.
# ---------------------------------------------------------------------------


def _rgb_to_hsv(image: Tensor) -> Tensor:
    r, g, _ = image.unbind(dim=-3)
    minc, maxc = torch.aminmax(image, dim=-3)
    eqc = maxc == minc
    ones = torch.ones_like(maxc)
    cr = maxc - minc
    s = cr / torch.where(eqc, ones, maxc)
    cr_div = torch.where(eqc, ones, cr).unsqueeze_(-3)
    rc, gc, bc = ((maxc.unsqueeze(-3) - image) / cr_div).unbind(-3)
    mask_r = maxc != r
    mask_g = maxc == g
    # hg must read bc before hr's sub_ mutates it in place; the order is load-bearing.
    hg = rc.add(2.0).sub_(bc).mul_(mask_g & mask_r)
    hr = bc.sub_(gc).mul_(~mask_r)
    hb = gc.add_(4.0).sub_(rc).mul_(mask_r & ~mask_g)
    h = hr.add_(hg).add_(hb).mul_(1.0 / 6.0).add_(1.0).fmod_(1.0)
    return torch.stack((h, s, maxc), dim=-3)


def _hsv_to_rgb(img: Tensor) -> Tensor:
    h, s, v = img.unbind(dim=-3)
    h6 = h.mul(6)
    i = torch.floor(h6)
    f = h6.sub_(i)
    i = i.to(dtype=torch.int32)
    sxf = s * f
    one_minus_s = 1.0 - s
    q = (1.0 - sxf).mul_(v).clamp_(0.0, 1.0)
    t = sxf.add_(one_minus_s).mul_(v).clamp_(0.0, 1.0)
    p = one_minus_s.mul_(v).clamp_(0.0, 1.0)
    i.remainder_(6)
    vpqt = torch.stack((v, p, q, t), dim=-3)
    sel = torch.tensor(
        [[0, 2, 1, 1, 3, 0], [3, 0, 0, 2, 1, 1], [1, 1, 3, 0, 0, 2]],
        dtype=torch.long,
        device=img.device,
    )
    sel = sel[:, i]
    if sel.ndim > 3:
        sel = sel.moveaxis(0, -3)
    return vpqt.gather(-3, sel)


def _luma(rgb: Tensor) -> Tensor:
    """Rec. 601 luma of an ``(N, 3, H, W)`` batch as ``(N, H, W)``.

    Saturation pulls each pixel toward this grey; contrast pulls toward its
    per-image mean.
    """
    return rgb[:, 0] * 0.299 + rgb[:, 1] * 0.587 + rgb[:, 2] * 0.114


# ---------------------------------------------------------------------------
# Motion blur kernel generation
# ---------------------------------------------------------------------------


def _motion_blur_kernel(kernel_size: int, angle: float, direction: float) -> np.ndarray:
    direction = (np.clip(direction, -1.0, 1.0) + 1.0) / 2.0
    k = np.zeros((kernel_size, kernel_size))
    k[kernel_size // 2, :] = np.array(
        [direction + ((1 - 2 * direction) / (kernel_size - 1)) * i for i in range(kernel_size)]
    )
    # Rotate
    ang_rad = np.deg2rad(angle)
    cos_a, sin_a = np.cos(ang_rad), np.sin(ang_rad)
    cy, cx = (kernel_size - 1) / 2, (kernel_size - 1) / 2
    rot = np.array(
        [
            [cos_a, sin_a, (1 - cos_a) * cx - sin_a * cy],
            [-sin_a, cos_a, sin_a * cx + (1 - cos_a) * cy],
            [0, 0, 1],
        ]
    )
    inv_rot = np.linalg.inv(rot)
    xs = np.arange(kernel_size)
    xx, yy = np.meshgrid(xs, xs)
    coords = np.stack([xx.ravel(), yy.ravel(), np.ones(kernel_size**2)])
    src = inv_rot @ coords
    out = np.zeros_like(k)
    for idx in range(coords.shape[1]):
        rx = max(min(int(src[0, idx] + 0.5), kernel_size - 1), 0)
        ry = max(min(int(src[1, idx] + 0.5), kernel_size - 1), 0)
        ox, oy = int(coords[0, idx]), int(coords[1, idx])
        out[oy, ox] = k[ry, rx]
    s = out.sum()
    if s > 0:
        out /= s
    return out


# ---------------------------------------------------------------------------
# Config block: embedding.augmentation
# ---------------------------------------------------------------------------

#: Sub-block → the parameters that must be spelled out once it is ``enabled``.
AUGMENTATION_PARAMS: dict[str, tuple[str, ...]] = {
    "color": ("aug_prob", "saturation_range", "contrast_range", "brightness_range", "hue_range"),
    "motion_blur": ("aug_prob", "kernel_sizes"),
    "background": ("dir", "aug_prob", "max_pool"),
}

#: What ``background.dir`` must hold, at any depth; the parse-time check and the pool
#: loader enumerate exactly this. Sub-folders are read so a store that caps files per
#: folder can hold a large set as shards; contiguous shards of the sorted names keep the
#: sorted pool, and so a seed's ``max_pool`` sample, unchanged.
_BACKGROUND_IMAGE_GLOB = "*.jpg"


_AUGMENTATION_BLOCK_SHAPE = """\
embedding:
  augmentation:
    color:       {enabled: bool, aug_prob, saturation_range, contrast_range, brightness_range, hue_range}
    motion_blur: {enabled: bool, aug_prob, kernel_sizes}
    background:  {enabled: bool, dir: pkg:<package>/<relpath> | /absolute/path, aug_prob, max_pool}"""


def parse_image_augmentation_cfg(
    embedding_cfg: dict[str, Any] | None, *, scope: str = "embedding"
) -> dict[str, dict[str, Any] | None]:
    """Validate a config's ``augmentation`` block and return one entry per part.

    ``<scope>.augmentation`` must declare all three sub-blocks — ``color``,
    ``motion_blur``, ``background`` — each a mapping with an explicit bool
    ``enabled``. Once a sub-block is enabled every one of its parameters is
    required and its value is checked against the domain
    :class:`ImageAugmentation` consumes; nothing is defaulted (the same contract
    as ``normalization``). ``background.dir`` is ``pkg:<package>/<relpath>`` or
    an absolute path and must be an existing directory holding ``*.jpg`` images.

    Args:
        embedding_cfg: The YAML ``embedding`` block (``TrainingRunConfig.embedding``).
        scope: Config path of ``embedding_cfg``, for error messages.

    Returns:
        ``{"color": cfg | None, "motion_blur": cfg | None, "background": cfg | None}``
        — ``None`` means disabled; ``background["dir"]`` is the resolved path.

    Raises:
        ValueError: The block, a sub-block, an ``enabled`` switch or a parameter
            is missing, a parameter is null or outside its domain, a key is
            unknown, or ``background.dir`` is neither absolute nor
            ``pkg:``-prefixed.
        FileNotFoundError: ``background.dir`` does not resolve to a directory, or
            that directory holds no ``*.jpg`` file.
    """
    if not isinstance(embedding_cfg, dict) or "augmentation" not in embedding_cfg:
        raise ValueError(
            f"{scope}.augmentation is required when algo_cfg.vision_obs_keys is set; "
            f"no augmentation is defaulted. Declare every part explicitly:\n"
            f"{_AUGMENTATION_BLOCK_SHAPE}"
        )
    where = f"{scope}.augmentation"
    aug_cfg = embedding_cfg["augmentation"]
    if not isinstance(aug_cfg, dict):
        raise ValueError(f"{where} must be a mapping, got {type(aug_cfg).__name__}")
    reject_unknown_keys(aug_cfg, AUGMENTATION_PARAMS, where=where)

    parsed: dict[str, dict[str, Any] | None] = {}
    for name, params in AUGMENTATION_PARAMS.items():
        sub_where = f"{where}.{name}"
        if name not in aug_cfg:
            raise ValueError(
                f"{sub_where} is required; declare it with enabled: false to turn it off"
            )
        block = aug_cfg[name]
        if not isinstance(block, dict) or not isinstance(block.get("enabled"), bool):
            raise ValueError(f"{sub_where} must be a mapping with an explicit bool 'enabled'")
        reject_unknown_keys(block, ("enabled", *params), where=sub_where)
        if not block["enabled"]:
            parsed[name] = None
            continue
        values: dict[str, Any] = {}
        for param in params:
            value = require_explicit(block, param, where=sub_where)
            if value is None:
                raise ValueError(f"{sub_where}.{param} must not be null")
            _check_param_value(value, param=param, where=f"{sub_where}.{param}")
            values[param] = value
        parsed[name] = values

    background = parsed["background"]
    if background is not None:
        background["dir"] = _resolve_background_dir(
            background["dir"], where=f"{where}.background.dir"
        )
    return parsed


def _is_finite_real(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value)


def _is_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _check_param_value(value: Any, *, param: str, where: str) -> None:
    """Reject a value :class:`ImageAugmentation` cannot consume, naming the key.

    Each domain is the consumer's: ``aug_prob`` gates ``torch.rand(n) < p``; a
    color range is unpacked as ``(lo, hi)`` into a uniform sampler;
    ``kernel_sizes`` feeds ``np.random.choice`` and a convolution centred on
    ``k // 2``, so an even size misaligns it and ``1`` divides by zero in
    :func:`_motion_blur_kernel` (a NaN kernel, not an error); ``max_pool`` is
    the ``random.sample`` count, and ``0`` leaves an empty pool that fails on
    the first background draw.
    """
    if param == "aug_prob":
        if not _is_finite_real(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{where} must be a probability in [0, 1], got {value!r}")
    elif param in ("saturation_range", "contrast_range", "brightness_range", "hue_range"):
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 2
            or not all(_is_finite_real(bound) for bound in value)
        ):
            raise ValueError(f"{where} must be a [lo, hi] pair of finite numbers, got {value!r}")
    elif param == "kernel_sizes":
        if (
            not isinstance(value, (list, tuple))
            or not value
            or not all(_is_int(k) and k >= 3 and k % 2 == 1 for k in value)
        ):
            raise ValueError(
                f"{where} must be a non-empty list of odd integers >= 3, got {value!r}"
            )
    elif param == "max_pool":
        if not _is_int(value) or value < 1:
            raise ValueError(f"{where} must be an integer >= 1, got {value!r}")
    elif param == "dir":
        return  # resolved, and existence-checked, by _resolve_background_dir
    else:
        raise ValueError(f"{where} has no value check; every AUGMENTATION_PARAMS entry needs one")


def _background_image_paths(bg_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(bg_dir, "**", _BACKGROUND_IMAGE_GLOB), recursive=True))


def _resolve_background_dir(raw: Any, *, where: str) -> str:
    """Resolve ``background.dir`` to an existing directory holding ``*.jpg`` images at any depth.

    Only ``pkg:<package>/<relpath>`` and absolute paths are accepted: a relative
    path would resolve against the process CWD, which differs between a launcher
    and a dex-scale rollout worker. The images are checked here, at parse time,
    because the constructor runs only where a transform is built — a dex-scale
    learner builds none, so its rollout workers would otherwise be the first to
    see an empty mount.
    """
    # The include resolver dispatches a scheme only when something follows the
    # colon, so a bare "pkg:" must be rejected here or it resolves against the CWD.
    if not isinstance(raw, str) or not (
        (raw.startswith("pkg:") and raw != "pkg:") or os.path.isabs(raw)
    ):
        raise ValueError(
            f"{where} must be an absolute path or pkg:<package>/<relpath> (resolved inside "
            f"that installed package), got {raw!r}"
        )
    resolved = resolve_path(raw)
    if not resolved.is_dir():
        raise FileNotFoundError(
            f"{where}={raw!r} resolved to {resolved}, which is not a directory. The "
            "distillation assets mount provides it; a local run needs the assets at that "
            "path, or set background.enabled: false."
        )
    if not _background_image_paths(str(resolved)):
        raise FileNotFoundError(
            f"{where}={raw!r} resolved to {resolved}, which holds no {_BACKGROUND_IMAGE_GLOB} "
            "file. The distillation assets mount provides them; a local run needs the assets "
            "at that path, or set background.enabled: false."
        )
    return str(resolved)


# ---------------------------------------------------------------------------
# Letterboxed images: the rows a frame occupies on its canvas
# ---------------------------------------------------------------------------


def frame_rows_from_letterbox(
    letterbox_rows: Mapping[str, Sequence[int]],
    vision_keys: Sequence[str],
    obs_space_shapes: Mapping[str, Sequence[int]] | None,
) -> dict[str, slice]:
    """Frame rows of the letterboxed vision keys, from the env's ``image_letterbox_rows``.

    ``letterbox_rows`` is ``EnvInfo.extras["image_letterbox_rows"]``: image key → the
    ``(start, stop)`` rows its frame occupies on the canvas, well formed since the env info
    was built. Keys the student does not consume are dropped; a vision key without an entry
    is a whole image. ``obs_space_shapes`` is ``EnvInfo.obs_space_shapes``: each image's
    per-env shape, ``(C, H, W)`` or ``(H, W)``, against which a declared span must fit —
    a span past the canvas would otherwise clamp silently in the frame view (or vanish,
    when it starts past the canvas) while the background buffer took the declared height.

    Raises:
        ValueError: A letterboxed vision key has no image shape in the env's observation
            space, or its declared span runs past the canvas.
    """
    shapes = obs_space_shapes or {}
    rows: dict[str, slice] = {}
    for key in vision_keys:
        if key not in letterbox_rows:
            continue
        start, stop = letterbox_rows[key]
        shape = shapes.get(key)
        if shape is None or len(shape) < 2:
            raise ValueError(
                f"image_letterbox_rows declares {key!r} but the env's observation space has no "
                f"image shape for it (got {None if shape is None else tuple(shape)}; "
                f"available: {sorted(shapes)})"
            )
        height = int(shape[-2])
        if stop > height:
            raise ValueError(
                f"image_letterbox_rows[{key!r}] = [{start}, {stop}] runs past the {height}-row "
                f"canvas of the {tuple(shape)} image; the frame must lie on the canvas"
            )
        rows[key] = slice(start, stop)
    return rows


def _check_mask_rows(mask: Tensor, rows: slice | None, height: int, key: str) -> None:
    """Check ``key``'s mask covers its frame rows: the whole image, or ``rows`` of the canvas."""
    mask_rows = mask.shape[-2]
    if rows is None:
        if mask_rows != height:
            raise ValueError(
                f"mask for {key!r} has {mask_rows} rows but the image has {height}; the stream is "
                "not letterboxed, so the two must agree"
            )
        return
    frame_rows = rows.stop - rows.start
    if mask_rows != frame_rows:
        raise ValueError(
            f"mask for {key!r} has {mask_rows} rows but the letterboxed image carries "
            f"{frame_rows} frame rows on a {height}-row canvas"
        )


# ---------------------------------------------------------------------------
# Main augmentation class
# ---------------------------------------------------------------------------


class ImageAugmentation:
    """GPU image augmentation with Warp kernels (PyTorch fallback).

    Applies per-env color jitter (saturation, contrast, brightness, hue
    via proper HSV conversion), per-frame directional motion blur, and
    depth-mask-based background replacement from natural images.

    Uses Warp GPU kernels when available for maximum throughput on CUDA.
    Falls back to equivalent PyTorch ops on CPU or when Warp is missing.

    Every key of an enabled config is read directly — the config is the single
    source of the values (see :func:`parse_image_augmentation_cfg`).

    Args:
        num_envs:         Number of parallel environments.
        device:           Torch device.
        color_cfg:        ``{aug_prob, saturation_range, contrast_range,
                          brightness_range, hue_range}``; ``None`` disables.
        motion_blur_cfg:  ``{aug_prob, kernel_sizes}``; ``None`` disables.
        background_cfg:   ``{dir, aug_prob, max_pool}`` with ``dir`` holding
                          ``*.jpg`` images; ``None`` disables. Crops take each
                          key's frame size (:meth:`ensure_bg_buffer`).

    Raises:
        FileNotFoundError: ``background_cfg["dir"]`` holds no ``*.jpg`` file.
    """

    @classmethod
    def from_config(
        cls, augmentation: dict[str, dict[str, Any] | None], num_envs: int, device: str
    ) -> "ImageAugmentation":
        """Build from a validated ``embedding.augmentation`` block.

        ``augmentation`` is what :func:`parse_image_augmentation_cfg` returned:
        the caller parses once, before any network is built, and this only
        wires the enabled parts.
        """
        aug = cls(
            num_envs=num_envs,
            device=device,
            color_cfg=augmentation["color"],
            motion_blur_cfg=augmentation["motion_blur"],
            background_cfg=augmentation["background"],
        )
        enabled = [name for name, cfg in augmentation.items() if cfg is not None]
        print(f"[vision] Image augmentation: {', '.join(enabled) or 'none'}")
        return aug

    def __init__(
        self,
        num_envs: int,
        device: str,
        *,
        color_cfg: dict[str, Any] | None,
        motion_blur_cfg: dict[str, Any] | None,
        background_cfg: dict[str, Any] | None,
    ) -> None:
        self.num_envs = num_envs
        self.device = device
        self._use_warp = _HAS_WARP and "cuda" in str(device)

        if self._use_warp:
            wp.set_device(str(device))

        # ── Background replacement state ─────────────────────────────
        self._bg = background_cfg is not None
        if self._bg:
            self._bg_prob = background_cfg["aug_prob"]
            self._bg_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
            # Crop size follows each key's frame (ensure_bg_buffer), not config: a
            # letterboxed key's frame is shorter than its canvas and than the other key's.
            self._bg_hw: dict[str, tuple[int, int]] = {}

            bg_dir = background_cfg["dir"]
            all_paths = _background_image_paths(bg_dir)
            if not all_paths:
                raise FileNotFoundError(
                    f"Background augmentation is enabled but {bg_dir} holds no "
                    f"{_BACKGROUND_IMAGE_GLOB} file. The distillation assets mount provides "
                    "them; otherwise set embedding.augmentation.background.enabled: false."
                )
            from PIL import Image
            from torchvision import transforms as T

            sampled = random.sample(all_paths, min(background_cfg["max_pool"], len(all_paths)))
            to_uint8_chw = T.PILToTensor()
            # uint8 CHW on the host — a quarter of the float pool; _crop_batch
            # converts to float after the copy to the device.
            self._bg_pool = [to_uint8_chw(Image.open(p).convert("RGB")) for p in sampled]
            # Per-image-key GPU buffers: allocated lazily on first use
            self._bg_buffers: dict[str, Tensor] = {}
            print(
                f"[augmentation] Background pool: {len(self._bg_pool)} images "
                f"(from {len(all_paths)} available)"
            )

        # ── Color jitter state ───────────────────────────────────────
        self._color = color_cfg is not None
        if self._color:
            self._color_prob = color_cfg["aug_prob"]
            self._sat_range = color_cfg["saturation_range"]
            self._con_range = color_cfg["contrast_range"]
            self._bri_range = color_cfg["brightness_range"]
            self._hue_range = color_cfg["hue_range"]
            self._color_params = torch.zeros(num_envs, 4, device=device)
            self._color_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
            self._randomize_color(torch.arange(num_envs, device=device))

        # ── Motion blur state ────────────────────────────────────────
        self._blur = motion_blur_cfg is not None
        if self._blur:
            self._blur_prob = motion_blur_cfg["aug_prob"]
            self._blur_kernels = motion_blur_cfg["kernel_sizes"]

    @property
    def background_enabled(self) -> bool:
        return self._bg

    def __call__(
        self,
        obs: dict[str, Tensor],
        image_keys: list[str],
        masks: dict[str, Tensor] | None = None,
        frame_rows: Mapping[str, slice] | None = None,
    ) -> dict[str, Tensor]:
        """Augment image observations; returns a shallow copy of ``obs``.

        Args:
            obs:        Observation dict.
            image_keys: Which obs keys contain images; each must be present.
            masks:      Depth-based masks for background replacement, image key
                        → ``(N, 1, h, W)`` with True/1 = background, at the frame
                        height. A key without a mask keeps its background.
            frame_rows: Image key → rows a letterboxed image's frame occupies on its
                        canvas. Every stage sees those rows only, so blur clamps at
                        the frame edge, the colour statistics cover the frame alone
                        and the bands stay black. A key without an entry is a whole
                        image.

        Raises:
            ValueError: An image key is absent from ``obs``, or a mask does not cover
                its key's frame rows.
        """
        result = dict(obs)
        for key in image_keys:
            if key not in result:
                raise ValueError(
                    f"Vision key {key!r} is not in the observation (keys: {sorted(result)}); "
                    "check algo_cfg.vision_obs_keys against the env"
                )
            img = result[key]
            mask = masks.get(key) if masks else None
            rows = frame_rows.get(key) if frame_rows else None
            if mask is not None:
                _check_mask_rows(mask, rows, img.shape[-2], key)
            if rows is None:
                result[key] = self._augment(img, key=key, mask=mask)
                continue
            # The stages return new tensors, so the frame view is augmented on its own
            # and written into a copy of the canvas; the bands never enter a stage.
            canvas = img.clone()
            canvas[:, :, rows] = self._augment(img[:, :, rows], key=key, mask=mask)
            result[key] = canvas
        return result

    def reset(self, env_ids: Tensor) -> None:
        if len(env_ids) == 0:
            return
        if self._bg:
            self._randomize_backgrounds(env_ids)
        if self._color:
            self._randomize_color(env_ids)

    # ------------------------------------------------------------------
    # Core augmentation
    # ------------------------------------------------------------------

    def _augment(self, img: Tensor, key: str = "", mask: Tensor | None = None) -> Tensor:
        # Order: background → color → motion blur
        if self._bg and mask is not None:
            img = self._background_replace(img, mask, key)
        if self._color:
            img = self._color_jitter(img)
        if self._blur:
            img = self._motion_blur(img)
        return img

    def _background_replace(self, img: Tensor, mask: Tensor, key: str) -> Tensor:
        """Replace background pixels with cached natural images.

        Args:
            img:  ``(N, 3, H, W)`` image tensor.
            mask: ``(N, 1, H, W)`` float/bool — True/1.0 = background.
            key:  Image key name, used to index per-key background buffers.

        Raises:
            KeyError: No buffer was allocated for ``key`` — the caller must run
                :meth:`ensure_bg_buffer` on the first frame.
        """
        if key not in self._bg_buffers:
            raise KeyError(
                f"no background buffer for {key!r}; ensure_bg_buffer(key, h, w) must run on "
                "the first frame before background replacement"
            )
        N = img.shape[0]
        active = self._bg_mask[:N]
        if not active.any():
            return img

        bg = self._bg_buffers[key][:N]
        mask_bool = mask[:N].bool()
        if mask_bool.dim() == 4:
            mask_bool = mask_bool.expand(-1, 3, -1, -1)

        img = img.clone()
        img[active] = torch.where(mask_bool[active], bg[active], img[active])
        return img

    def _color_jitter(self, img: Tensor) -> Tensor:
        N = img.shape[0]
        mask = self._color_mask[:N]
        if not mask.any():
            return img

        aug = img[mask].contiguous()
        b, _, h, w = aug.shape
        params = self._color_params[mask]

        if self._use_warp:
            dev = str(aug.device)
            # Saturation
            gray = _luma(aug)
            wp.launch(
                _wp_saturation,
                dim=[b, h, w],
                inputs=[wp.from_torch(aug), wp.from_torch(gray), wp.from_torch(params[:, 0])],
                outputs=[wp.from_torch(aug)],
                device=dev,
            )
            # Contrast
            gray = _luma(aug)
            avg = gray.mean(dim=(-2, -1))
            wp.launch(
                _wp_contrast,
                dim=[b, h, w],
                inputs=[wp.from_torch(aug), wp.from_torch(avg), wp.from_torch(params[:, 1])],
                outputs=[wp.from_torch(aug)],
                device=dev,
            )
            # Brightness
            wp.launch(
                _wp_brightness,
                dim=[b, h, w],
                inputs=[wp.from_torch(aug), wp.from_torch(params[:, 2])],
                outputs=[wp.from_torch(aug)],
                device=dev,
            )
            # Hue (via HSV)
            hsv = _rgb_to_hsv(aug)
            hue = hsv[:, 0].contiguous()
            wp.launch(
                _wp_hue_shift,
                dim=[b, h, w],
                inputs=[wp.from_torch(hue), wp.from_torch(params[:, 3])],
                outputs=[wp.from_torch(hue)],
                device=dev,
            )
            aug = _hsv_to_rgb(torch.stack((hue, hsv[:, 1], hsv[:, 2]), dim=-3))
        else:
            # Reference for the Warp path: the same stages, order and per-stage
            # arithmetic as the kernels above, so both produce the same pixels.
            sat, con, bri = (params[:, i].view(b, 1, 1, 1) for i in range(3))
            gray = _luma(aug).unsqueeze(1)
            aug = (gray + sat * (aug - gray)).clamp_(0.0, 1.0)
            avg = _luma(aug).mean(dim=(-2, -1)).view(b, 1, 1, 1)
            aug = (avg + con * (aug - avg)).clamp_(0.0, 1.0)
            aug = (aug * bri).clamp_(0.0, 1.0)
            hsv = _rgb_to_hsv(aug)
            hue = hsv[:, 0] + params[:, 3].view(b, 1, 1)
            hue = torch.where(hue >= 1.0, hue - 1.0, torch.where(hue < 0.0, hue + 1.0, hue))
            aug = _hsv_to_rgb(torch.stack((hue, hsv[:, 1], hsv[:, 2]), dim=-3))

        img = img.clone()
        img[mask] = aug
        return img

    def _motion_blur(self, img: Tensor) -> Tensor:
        N = img.shape[0]
        blur_mask = torch.rand(N, device=self.device) < self._blur_prob
        if not blur_mask.any():
            return img

        angle = float(np.random.rand() * 180.0)
        direction = float(2 * (np.random.rand() - 0.5))
        k_size = int(np.random.choice(self._blur_kernels))
        kernel = _motion_blur_kernel(k_size, angle, direction)
        kernel_t = torch.from_numpy(kernel.reshape(1, k_size, k_size).astype(np.float32)).to(
            self.device
        )

        aug = img[blur_mask].contiguous()
        b, _, h, w = aug.shape

        if self._use_warp:
            wp.launch(
                _wp_conv2d,
                dim=[b, h, w],
                inputs=[wp.from_torch(aug), wp.from_torch(kernel_t), k_size // 2, 0.7, w, h],
                outputs=[wp.from_torch(aug)],
                device=str(aug.device),
            )
        else:
            import torch.nn.functional as F

            pad = k_size // 2
            k = kernel_t.unsqueeze(0)  # (1, 1, k, k)
            C = aug.shape[1]
            blurred = F.conv2d(aug.reshape(-1, 1, h, w), k, padding=pad).reshape(-1, C, h, w)
            aug = 0.7 * blurred + 0.3 * aug

        img = img.clone()
        img[blur_mask] = aug
        return img

    # ------------------------------------------------------------------
    # Randomization
    # ------------------------------------------------------------------

    def _randomize_backgrounds(self, env_ids: Tensor) -> None:
        """Resample which envs get background aug and assign new background images."""
        n = len(env_ids)

        # Decide which envs get background replacement this episode
        self._bg_mask[env_ids] = torch.rand(n, device=self.device) < self._bg_prob

        # Sample and assign backgrounds for active envs
        active_ids = env_ids[self._bg_mask[env_ids]]
        if len(active_ids) == 0:
            return

        na = len(active_ids)
        keys = list(self._bg_buffers.keys())

        for key in keys:
            buf = self._bg_buffers[key]
            sampled = random.choices(self._bg_pool, k=na)
            crops = self._crop_batch(sampled, *self._bg_hw[key])
            buf[active_ids] = crops  # indexed write into pre-allocated buffer

    def _crop_batch(self, tensors: list[Tensor], h: int, w: int) -> Tensor:
        """Random-crop uint8 pool images to ``(h, w)``; a float batch on the device.

        Each crop is copied as uint8 and converted on the device, so the pool
        and the bytes moved per reset stay a quarter of their float size.
        """
        crops = []
        for t in tensors:
            _, sh, sw = t.shape
            y0 = random.randint(0, max(sh - h, 0))
            x0 = random.randint(0, max(sw - w, 0))
            crop = t[:, y0 : y0 + h, x0 : x0 + w]
            crop = crop.to(self.device).float().div_(255)
            if crop.shape[1] < h or crop.shape[2] < w:
                import torch.nn.functional as F

                crop = F.interpolate(
                    crop.unsqueeze(0),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            crops.append(crop)
        return torch.stack(crops)

    def ensure_bg_buffer(self, key: str, h: int, w: int) -> None:
        """Lazily allocate a per-key background buffer sized like the key's frame."""
        if not self._bg:
            return
        if key not in self._bg_buffers:
            self._bg_buffers[key] = torch.zeros(
                self.num_envs, 3, h, w, dtype=torch.float32, device=self.device
            )
            # Crops follow the frame size, so a pool image is never resized to a guess.
            self._bg_hw[key] = (h, w)
            # Initialize backgrounds for all envs
            self._randomize_backgrounds(torch.arange(self.num_envs, device=self.device))

    def _randomize_color(self, env_ids: Tensor) -> None:
        n = len(env_ids)
        self._color_params[env_ids, 0] = self._uniform(n, *self._sat_range)
        self._color_params[env_ids, 1] = self._uniform(n, *self._con_range)
        self._color_params[env_ids, 2] = self._uniform(n, *self._bri_range)
        self._color_params[env_ids, 3] = self._uniform(n, *self._hue_range)
        self._color_mask[env_ids] = torch.rand(n, device=self.device) < self._color_prob

    def _uniform(self, n: int, lo: float, hi: float) -> Tensor:
        return torch.rand(n, device=self.device) * (hi - lo) + lo


# ---------------------------------------------------------------------------
# VisionObsTransform — opaque obs-transform interface for rollout policies
# ---------------------------------------------------------------------------


class VisionObsTransform:
    """Callable obs transform that augments image keys in a rollout obs dict.

    Owns the :class:`ImageAugmentation` instance, the list of image keys, and
    the ``img_X`` → ``mask_X`` convention used by dextrah-style envs to feed
    depth masks for background replacement.  Consumers (DAgger and its rollout
    policy) treat instances of this class as opaque ``Callable[[obs, masks],
    obs]`` — they don't need to know what augmentation runs or which keys are
    images.

    With background replacement enabled, every ``img_<x>`` key needs its
    ``mask_<x>`` on each call — a frame without one raises rather than
    training on an un-replaced background. With it disabled, masks are ignored.

    ``frame_rows`` names the letterboxed keys (a shorter render centred on a black
    canvas) with the rows their frame occupies; those keys are augmented on the
    frame rows only and their masks stay at the render height.

    Usage::

        vision_keys = ["img_left", "img_wrist"]
        transform = VisionObsTransform.from_config(
            parse_image_augmentation_cfg(embedding_cfg), vision_keys, num_envs=4096, device="cuda",
            frame_rows=frame_rows_from_letterbox(
                env_info.extras.get("image_letterbox_rows", {}), vision_keys,
                env_info.obs_space_shapes))
        algo = DAgger(..., obs_transform=transform)
    """

    def __init__(
        self,
        image_aug: ImageAugmentation | None,
        vision_keys: list[str],
        frame_rows: Mapping[str, slice] | None = None,
    ) -> None:
        self.image_aug = image_aug
        self.vision_keys = list(vision_keys)
        self.mask_keys = {k: k.replace("img_", "mask_") for k in self.vision_keys}
        self.frame_rows: dict[str, slice] = {} if frame_rows is None else dict(frame_rows)
        self._bg_initialized = False

    @classmethod
    def from_config(
        cls,
        augmentation: dict[str, dict[str, Any] | None],
        vision_keys: list[str],
        num_envs: int,
        device: str,
        frame_rows: Mapping[str, slice] | None = None,
    ) -> "VisionObsTransform":
        aug = ImageAugmentation.from_config(augmentation, num_envs, device)
        return cls(aug, vision_keys, frame_rows)

    def __call__(
        self,
        obs: dict[str, Tensor],
        masks: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Augment image entries in *obs*.  Returns a new dict (caller-safe).

        *masks* is the env's aux-info mask dict (e.g. ``{"mask_left": ...}``);
        the transform translates it into per-image-key masks via the
        ``img_X`` → ``mask_X`` convention.

        Raises:
            ValueError: Background replacement is enabled and a vision key's
                mask is absent from *masks*.
        """
        if not self.vision_keys or self.image_aug is None:
            return obs

        if not self._bg_initialized:
            for key in self.vision_keys:
                if key in obs and obs[key].dim() == 4:
                    _, _, h, w = obs[key].shape
                    rows = self.frame_rows.get(key)
                    if rows is not None:
                        h = rows.stop - rows.start  # the background pastes into the frame
                    self.image_aug.ensure_bg_buffer(key, h, w)
            self._bg_initialized = True

        aug_masks = None
        if self.image_aug.background_enabled:
            missing = [m for m in self.mask_keys.values() if masks is None or m not in masks]
            if missing:
                raise ValueError(
                    f"Background augmentation is enabled but depth mask(s) {missing} are "
                    f"missing from info['aux_info'] (got {sorted(masks) if masks else []}): "
                    "either the env exposes none (dextrah: env.enable_mask_augmentation=True) "
                    "or the host did not pass this frame's info to observe_step (the "
                    "reset frame included, and the horizon-end frame: a host transforms the "
                    "boundary frame once after observe_step(final_info) and hands that frame to "
                    "estimate_value, which never transforms; the step's masks are consumed by the "
                    "one transform). Otherwise set "
                    "embedding.augmentation.background.enabled: false."
                )
            aug_masks = {img: masks[m] for img, m in self.mask_keys.items()}
        return self.image_aug(dict(obs), self.vision_keys, masks=aug_masks, frame_rows=self.frame_rows)

    def reset(self, dones: Tensor) -> None:
        if self.image_aug is None:
            return
        done_ids = dones.nonzero(as_tuple=True)[0]
        if len(done_ids) > 0:
            self.image_aug.reset(done_ids)
