"""Tests for GPU image augmentation and its ``embedding.augmentation`` config block."""

import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms.v2.functional._color import _rgb_to_hsv as torchvision_rgb_to_hsv

import dex_rl
from dex_rl.algos.dagger import assembly as dagger_assembly
from dex_rl.utils import image_augmentation as image_augmentation_module
from dex_rl.utils.image_augmentation import (
    ImageAugmentation,
    VisionObsTransform,
    _hsv_to_rgb,
    _rgb_to_hsv,
    frame_rows_from_letterbox,
    parse_image_augmentation_cfg,
)

COLOR_CFG = {
    "aug_prob": 1.0,
    "saturation_range": [0.5, 1.5],
    "contrast_range": [0.5, 1.5],
    "brightness_range": [0.85, 1.5],
    "hue_range": [-0.99, 0.99],
}
BLUR_CFG = {"aug_prob": 0.1, "kernel_sizes": [9, 11, 13, 15, 17]}
DEX_RL_PKG_DIR = Path(dex_rl.__file__).parent.resolve()

requires_warp_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and image_augmentation_module._HAS_WARP),
    reason="the Warp kernels run on CUDA only",
)


def _make_obs(num_envs=4, H=64, W=128):
    return {
        "img_left": torch.rand(num_envs, 3, H, W),
        "img_right": torch.rand(num_envs, 3, H, W),
        "proprio": torch.randn(num_envs, 10),
    }


def _aug(num_envs=4, *, color=None, blur=None, background=None):
    return ImageAugmentation(
        num_envs=num_envs,
        device="cpu",
        color_cfg=color,
        motion_blur_cfg=blur,
        background_cfg=background,
    )


def _make_bg_dir(tmp_path, num_images=5, h=480, w=640):
    """Fill a temp dir with fake background .jpg images."""
    bg_dir = tmp_path / "voc"
    bg_dir.mkdir()
    for i in range(num_images):
        img = Image.fromarray(np.random.randint(0, 255, (h, w, 3), dtype=np.uint8))
        img.save(bg_dir / f"bg_{i}.jpg")
    return bg_dir


def _bg_cfg(bg_dir, aug_prob=1.0, max_pool=5):
    return {"dir": str(bg_dir), "aug_prob": aug_prob, "max_pool": max_pool}


# A 44-row wrist render letterboxed onto the 64-row canvas: rows 10-53 are frame, the rest bands.
WRIST_ROWS = slice(10, 54)


def _letterboxed(num_envs=4, H=64, W=128, rows=WRIST_ROWS):
    """A canvas whose frame rows hold a random render and whose bands are black."""
    canvas = torch.zeros(num_envs, 3, H, W)
    canvas[:, :, rows] = torch.rand(num_envs, 3, rows.stop - rows.start, W)
    return canvas


def _seeded(fn, seed=0):
    """Run ``fn`` with every RNG the augmenter draws from pinned."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    return fn()


def _embedding_cfg(bg_dir=None):
    """A complete ``embedding`` block; background is enabled iff a dir is given."""
    background = {"enabled": False}
    if bg_dir is not None:
        background = {"enabled": True, "dir": str(bg_dir), "aug_prob": 0.5, "max_pool": 500}
    return {
        "augmentation": {
            "color": {"enabled": True, **COLOR_CFG},
            "motion_blur": {"enabled": True, **BLUR_CFG},
            "background": background,
        }
    }


# ==================================================================
# Color / blur / passthrough
# ==================================================================


def test_color_jitter_changes_images():
    aug = _aug(
        color={
            "aug_prob": 1.0,
            "saturation_range": [0.2, 2.0],
            "contrast_range": [0.2, 2.0],
            "brightness_range": [0.5, 2.0],
            "hue_range": [-0.2, 0.2],
        }
    )
    obs = _make_obs()
    orig = obs["img_left"].clone()
    result = aug(obs, image_keys=["img_left", "img_right"])
    # At least some pixels should change
    assert not torch.allclose(result["img_left"], orig, atol=1e-3)


def test_output_clamped():
    aug = _aug(
        color={
            "aug_prob": 1.0,
            "saturation_range": [3.0, 4.0],
            "contrast_range": [3.0, 4.0],
            "brightness_range": [3.0, 4.0],
            "hue_range": [-0.5, 0.5],
        }
    )
    obs = _make_obs()
    result = aug(obs, image_keys=["img_left"])
    assert result["img_left"].min() >= 0.0
    assert result["img_left"].max() <= 1.0


def test_reset_resamples_params():
    aug = _aug(color=COLOR_CFG)
    before = aug._color_params.clone()
    aug.reset(torch.tensor([0, 2]))
    after = aug._color_params
    # Envs 0, 2 should change; 1, 3 should not
    assert not torch.allclose(after[0], before[0])
    assert torch.allclose(after[1], before[1])
    assert not torch.allclose(after[2], before[2])
    assert torch.allclose(after[3], before[3])


def test_motion_blur():
    aug = _aug(blur={"aug_prob": 1.0, "kernel_sizes": [5]})
    obs = _make_obs()
    result = aug(obs, image_keys=["img_left"])
    assert result["img_left"].shape == obs["img_left"].shape
    assert torch.isfinite(result["img_left"]).all()


def test_no_aug_passthrough():
    aug = _aug()
    assert not aug.background_enabled
    obs = _make_obs()
    orig = obs["img_left"].clone()
    result = aug(obs, image_keys=["img_left"])
    assert torch.allclose(result["img_left"], orig)


def test_non_image_keys_unchanged():
    aug = _aug(color=COLOR_CFG)
    obs = _make_obs()
    orig_proprio = obs["proprio"].clone()
    result = aug(obs, image_keys=["img_left"])
    assert torch.allclose(result["proprio"], orig_proprio)


def test_missing_vision_key_raises():
    aug = _aug(color=COLOR_CFG)
    obs = {"img_left": torch.rand(4, 3, 8, 8)}
    with pytest.raises(ValueError, match="img_right"):
        aug(obs, image_keys=["img_left", "img_right"])


def test_ctor_reads_every_param_without_defaults():
    with pytest.raises(KeyError, match="hue_range"):
        _aug(color={k: v for k, v in COLOR_CFG.items() if k != "hue_range"})
    with pytest.raises(KeyError, match="kernel_sizes"):
        _aug(blur={"aug_prob": 0.1})


def _hsv_probe_images():
    """Random pixels plus the ones whose hue the max/tie-break masks decide."""
    torch.manual_seed(0)
    degenerate = [
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        (0.5, 0.5, 0.5),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.7, 0.7, 0.2),  # ties at the max
        (0.2, 0.7, 0.7),
        (0.7, 0.2, 0.7),
        (0.7, 0.2, 0.2),  # ties at the min
        (0.2, 0.7, 0.2),
        (0.2, 0.2, 0.7),
        (0.5, 0.5, 0.5 - 1e-6),  # near-grey
    ]
    return [torch.rand(2, 3, 8, 16), torch.tensor(degenerate).T.reshape(1, 3, 1, -1)]


def test_hsv_round_trip_is_exact():
    for image in _hsv_probe_images():
        error = (_hsv_to_rgb(_rgb_to_hsv(image)) - image).abs().max().item()
        assert error <= 1e-6, f"max|hsv_to_rgb(rgb_to_hsv(rgb)) - rgb| = {error}"


def test_rgb_to_hsv_matches_torchvision():
    for image in _hsv_probe_images():
        error = (_rgb_to_hsv(image) - torchvision_rgb_to_hsv(image)).abs().max().item()
        assert error <= 1e-6, f"max|hsv - torchvision hsv| = {error}"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_warp_cuda)])
def test_identity_color_params_leave_image_unchanged(device):
    # cpu exercises the PyTorch fallback, cuda the Warp kernels.
    identity = {
        "aug_prob": 1.0,
        "saturation_range": [1.0, 1.0],
        "contrast_range": [1.0, 1.0],
        "brightness_range": [1.0, 1.0],
        "hue_range": [0.0, 0.0],
    }
    aug = ImageAugmentation(
        num_envs=4, device=device, color_cfg=identity, motion_blur_cfg=None, background_cfg=None
    )
    image = torch.rand(4, 3, 32, 48, device=device)

    result = aug({"img_left": image}, image_keys=["img_left"])["img_left"]

    error = (result - image).abs().max().item()
    assert error <= 1e-5, f"identity colour params changed the image by max {error}"


@requires_warp_cuda
def test_warp_and_torch_fallback_color_jitter_agree(monkeypatch):
    """Pins the PyTorch fallback to the Warp kernels at 1e-5.

    Each RGB stage is the same two- or three-op float32 expression on both
    sides, so they differ by at most the one rounding nvcc saves by fusing
    ``g + s * (c - g)`` into an FMA (~6e-8 per stage). The hue stage is the same
    torch HSV code on both. Its forward pass divides by the chroma, so a one-ulp
    RGB difference becomes 1/chroma ulps of hue; the inverse multiplies it back
    by the chroma, but only after ``h * 6`` and the sextant split, so the pixels
    come out about 6 ulp apart, and a sextant flip at a boundary adds a few more
    (measured ~1e-6). 1e-5 leaves an order of magnitude and still catches a
    formula or op-order change, which shows up at 1e-2 and above.
    """

    def build():
        torch.manual_seed(0)  # same sampled params and env mask in both instances
        return ImageAugmentation(
            num_envs=8,
            device="cuda",
            color_cfg=COLOR_CFG,
            motion_blur_cfg=None,
            background_cfg=None,
        )

    warp_aug = build()
    monkeypatch.setattr(image_augmentation_module, "_HAS_WARP", False)
    fallback_aug = build()
    image = torch.rand(8, 3, 32, 48, device="cuda")

    warp_out = warp_aug({"img_left": image}, image_keys=["img_left"])["img_left"]
    fallback_out = fallback_aug({"img_left": image}, image_keys=["img_left"])["img_left"]

    error = (warp_out - fallback_out).abs().max().item()
    assert error <= 1e-5, f"Warp and fallback colour jitter differ by max {error}"


# ==================================================================
# Background augmentation
# ==================================================================


def test_background_aug_replaces_pixels(tmp_path):
    """Background pixels (mask=True) should be replaced."""
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path)))
    assert aug.background_enabled
    aug.ensure_bg_buffer("img_left", 64, 128)

    obs = _make_obs()
    orig = obs["img_left"].clone()
    # mask=True everywhere → all pixels replaced with background
    masks = {"img_left": torch.ones(4, 1, 64, 128)}
    result = aug(obs, image_keys=["img_left"], masks=masks)
    assert not torch.allclose(result["img_left"], orig, atol=1e-3)


def test_background_aug_no_mask_no_change(tmp_path):
    """Without mask, background aug should not activate."""
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path)))
    aug.ensure_bg_buffer("img_left", 64, 128)

    obs = _make_obs()
    orig = obs["img_left"].clone()
    result = aug(obs, image_keys=["img_left"], masks=None)
    # Only color/motion_blur would change it, and neither is enabled
    assert torch.allclose(result["img_left"], orig)


def test_background_aug_respects_mask(tmp_path):
    """Only background pixels (mask=True) should change."""
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path)))
    aug.ensure_bg_buffer("img_left", 64, 128)

    obs = _make_obs()
    orig = obs["img_left"].clone()
    # Mask: top half is background, bottom half is foreground
    mask = torch.zeros(4, 1, 64, 128)
    mask[:, :, :32, :] = 1.0
    result = aug(obs, image_keys=["img_left"], masks={"img_left": mask})

    # Bottom half (foreground) should be unchanged
    assert torch.allclose(result["img_left"][:, :, 32:, :], orig[:, :, 32:, :])


def test_background_aug_reset_resamples(tmp_path):
    """Resetting should keep the cached background buffer valid."""
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path, num_images=10), max_pool=10))
    aug.ensure_bg_buffer("img_left", 64, 128)
    before = aug._bg_buffers["img_left"][0].clone()
    aug.reset(torch.tensor([0]))
    after = aug._bg_buffers["img_left"][0]
    # The crop is random, so only shape and finiteness are guaranteed
    assert after.shape == before.shape
    assert torch.isfinite(after).all()


def test_background_aug_stereo_different_per_key(tmp_path):
    """Left and right images get independent background buffers."""
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path, num_images=10), max_pool=10))
    aug.ensure_bg_buffer("img_left", 64, 128)
    aug.ensure_bg_buffer("img_right", 64, 128)

    assert "img_left" in aug._bg_buffers
    assert "img_right" in aug._bg_buffers
    assert aug._bg_buffers["img_left"].shape == (4, 3, 64, 128)


# ==================================================================
# Letterboxed images
# ==================================================================


def test_letterboxed_key_is_augmented_on_its_frame_rows_only():
    """Blur and colour see the frame alone: same result as augmenting the bare render."""
    aug = _aug(color=COLOR_CFG, blur={"aug_prob": 1.0, "kernel_sizes": [9]})
    canvas = _letterboxed()
    frame = canvas[:, :, WRIST_ROWS].clone()
    rows = {"img_wrist": WRIST_ROWS}

    on_canvas = _seeded(lambda: aug({"img_wrist": canvas}, ["img_wrist"], frame_rows=rows))
    on_frame = _seeded(lambda: aug({"img_wrist": frame}, ["img_wrist"]))

    assert not torch.allclose(on_canvas["img_wrist"][:, :, WRIST_ROWS], frame)
    torch.testing.assert_close(on_canvas["img_wrist"][:, :, WRIST_ROWS], on_frame["img_wrist"])
    assert torch.equal(on_canvas["img_wrist"][:, :, :10], torch.zeros(4, 3, 10, 128))
    assert torch.equal(on_canvas["img_wrist"][:, :, 54:], torch.zeros(4, 3, 10, 128))
    assert torch.equal(canvas[:, :, WRIST_ROWS], frame)  # the input canvas is left alone


@requires_warp_cuda
def test_letterboxed_blur_clamps_at_the_frame_edge_on_the_warp_path():
    """The Warp kernel clamps at the frame edge: no black band is read into the edge rows.

    Only observable here — the CPU fallback zero-pads, which at a black band is the same
    picture as reading the band.
    """
    aug = ImageAugmentation(
        num_envs=4,
        device="cuda",
        color_cfg=None,
        motion_blur_cfg={"aug_prob": 1.0, "kernel_sizes": [9]},
        background_cfg=None,
    )
    canvas = _letterboxed().cuda()
    frame = canvas[:, :, WRIST_ROWS].clone()
    rows = {"img_wrist": WRIST_ROWS}

    on_rows = _seeded(lambda: aug({"img_wrist": canvas}, ["img_wrist"], frame_rows=rows))
    on_frame = _seeded(lambda: aug({"img_wrist": frame}, ["img_wrist"]))
    on_canvas = _seeded(lambda: aug({"img_wrist": canvas}, ["img_wrist"]))

    torch.testing.assert_close(on_rows["img_wrist"][:, :, WRIST_ROWS], on_frame["img_wrist"])
    # Blurring the whole canvas darkens the four rows next to each band (kernel 9 // 2).
    edge = on_canvas["img_wrist"][:, :, 10:14] - on_rows["img_wrist"][:, :, 10:14]
    assert edge.abs().max() > 0.05
    assert torch.equal(on_rows["img_wrist"][:, :, :10], torch.zeros(4, 3, 10, 128, device="cuda"))


def test_empty_frame_rows_take_the_whole_image_path():
    aug = _aug(color=COLOR_CFG, blur={"aug_prob": 1.0, "kernel_sizes": [9]})
    obs = _make_obs()
    plain = _seeded(lambda: aug(obs, ["img_left"]))["img_left"]
    empty_rows = _seeded(lambda: aug(obs, ["img_left"], frame_rows={}))["img_left"]
    torch.testing.assert_close(plain, empty_rows)


def test_background_buffers_take_each_keys_own_frame_size(tmp_path):
    """A letterboxed key's crops are frame-sized, its neighbour's canvas-sized."""
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path)))
    aug.ensure_bg_buffer("img_left", 64, 128)
    aug.ensure_bg_buffer("img_wrist", 44, 128)
    aug.reset(torch.arange(4))  # resamples every key at its own size

    assert aug._bg_buffers["img_left"].shape == (4, 3, 64, 128)
    assert aug._bg_buffers["img_wrist"].shape == (4, 3, 44, 128)


def test_letterboxed_background_pastes_into_the_frame_rows(tmp_path):
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path)))
    aug.ensure_bg_buffer("img_wrist", 44, 128)
    canvas = _letterboxed()
    masks = {"img_wrist": torch.ones(4, 1, 44, 128)}  # render height, all background

    result = aug(
        {"img_wrist": canvas}, ["img_wrist"], masks=masks, frame_rows={"img_wrist": WRIST_ROWS}
    )

    wrist = result["img_wrist"]
    torch.testing.assert_close(wrist[:, :, WRIST_ROWS], aug._bg_buffers["img_wrist"])
    assert torch.equal(wrist[:, :, :10], torch.zeros(4, 3, 10, 128))
    assert torch.equal(wrist[:, :, 54:], torch.zeros(4, 3, 10, 128))


def test_mask_must_cover_its_keys_frame_rows(tmp_path):
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path)))
    aug.ensure_bg_buffer("img_wrist", 44, 128)
    obs = {"img_wrist": _letterboxed()}
    rows = {"img_wrist": WRIST_ROWS}

    canvas_mask = {"img_wrist": torch.ones(4, 1, 64, 128)}
    with pytest.raises(ValueError, match=r"'img_wrist' has 64 rows.*44 frame rows on a 64-row"):
        aug(obs, ["img_wrist"], masks=canvas_mask, frame_rows=rows)
    frame_mask = {"img_wrist": torch.ones(4, 1, 44, 128)}
    with pytest.raises(ValueError, match=r"'img_wrist' has 44 rows but the image has 64"):
        aug(obs, ["img_wrist"], masks=frame_mask)


# Per-env observation shapes of a left + wrist student: channel-first images.
LEFT_WRIST_SHAPES = {"img_left": (3, 120, 160), "img_wrist": (3, 120, 160), "proprio": (7,)}


def test_frame_rows_from_letterbox_keeps_the_vision_keys_only():
    rows = frame_rows_from_letterbox(
        {"img_wrist": [10, 110], "img_other": [0, 5]}, ["img_left", "img_wrist"], LEFT_WRIST_SHAPES
    )
    assert rows == {"img_wrist": slice(10, 110)}
    assert frame_rows_from_letterbox({}, ["img_left", "img_wrist"], LEFT_WRIST_SHAPES) == {}
    # Without shapes there is nothing to check as long as nothing is letterboxed.
    assert frame_rows_from_letterbox({}, ["img_left"], None) == {}


def test_frame_rows_from_letterbox_accepts_a_single_channel_image():
    rows = frame_rows_from_letterbox({"depth": [10, 110]}, ["depth"], {"depth": (120, 160)})
    assert rows == {"depth": slice(10, 110)}


@pytest.mark.parametrize("span", [[10, 130], [130, 200], [0, 121]])
def test_frame_rows_from_letterbox_rejects_a_span_past_the_canvas(span):
    """A declared frame past the canvas would clamp (or vanish) silently in the frame view."""
    with pytest.raises(ValueError, match=rf"\[{span[0]}, {span[1]}\] runs past the 120-row canvas"):
        frame_rows_from_letterbox({"img_wrist": span}, ["img_wrist"], LEFT_WRIST_SHAPES)


def test_frame_rows_from_letterbox_needs_the_images_shape():
    with pytest.raises(ValueError, match="no image shape for it"):
        frame_rows_from_letterbox(
            {"img_wrist": [10, 110]}, ["img_wrist"], {"img_left": (3, 120, 160)}
        )
    with pytest.raises(ValueError, match="no image shape for it"):
        frame_rows_from_letterbox({"img_wrist": [10, 110]}, ["img_wrist"], None)
    with pytest.raises(ValueError, match="no image shape for it"):
        frame_rows_from_letterbox({"img_wrist": [10, 110]}, ["img_wrist"], {"img_wrist": (19200,)})


def test_background_pool_is_uint8_and_matches_the_float_reference(tmp_path):
    """The pool stays uint8 on the host; converting after the crop gives ToTensor's pixels."""
    bg_dir = _make_bg_dir(tmp_path, num_images=1, h=48, w=96)
    aug = _aug(background=_bg_cfg(bg_dir, max_pool=1))
    (pool_image,) = aug._bg_pool
    assert pool_image.dtype == torch.uint8

    # Frame == pool image size, so every crop is the whole image and no RNG is involved.
    aug.ensure_bg_buffer("img_left", 48, 96)

    reference = T.ToTensor()(Image.open(bg_dir / "bg_0.jpg").convert("RGB"))
    assert torch.equal(aug._bg_buffers["img_left"], reference.expand(4, -1, -1, -1))


def test_background_aug_empty_dir_raises(tmp_path):
    """An enabled background dir without images is a broken asset mount, not a no-op."""
    with pytest.raises(FileNotFoundError, match=r"no \*\.jpg"):
        _aug(background=_bg_cfg(tmp_path))


def test_background_pool_reads_sharded_sub_folders_in_the_flat_order(tmp_path):
    """Contiguous shards of the sorted names draw the same seeded pool as the flat dir."""
    flat = _make_bg_dir(tmp_path, num_images=7, h=8, w=8)
    sharded = tmp_path / "sharded"
    for index, image in enumerate(sorted(flat.iterdir())):
        shard = sharded / f"{index // 3:03d}"
        shard.mkdir(parents=True, exist_ok=True)
        (shard / image.name).write_bytes(image.read_bytes())
    pools = []
    for bg_dir in (flat, sharded):
        random.seed(0)
        pools.append(_aug(background=_bg_cfg(bg_dir, max_pool=4))._bg_pool)
    assert len(pools[1]) == 4
    assert all(torch.equal(a, b) for a, b in zip(*pools, strict=True))


def test_background_replace_without_buffer_raises(tmp_path):
    """Replacing before ensure_bg_buffer ran is a wiring bug and must not pass silently."""
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path)))
    obs = _make_obs()
    with pytest.raises(KeyError, match="ensure_bg_buffer"):
        aug(obs, image_keys=["img_left"], masks={"img_left": torch.ones(4, 1, 64, 128)})


# ==================================================================
# parse_image_augmentation_cfg
# ==================================================================


@pytest.mark.parametrize("embedding_cfg", [None, {}, {"vision": {"keys": ["img_left"]}}])
def test_parse_rejects_missing_block(embedding_cfg):
    with pytest.raises(ValueError, match=r"embedding\.augmentation is required"):
        parse_image_augmentation_cfg(embedding_cfg)


def test_parse_rejects_missing_sub_block():
    cfg = _embedding_cfg()
    del cfg["augmentation"]["background"]
    with pytest.raises(ValueError, match=r"embedding\.augmentation\.background is required"):
        parse_image_augmentation_cfg(cfg)


@pytest.mark.parametrize("enabled", [None, "true", 1])
def test_parse_rejects_missing_or_non_bool_enabled(enabled):
    cfg = _embedding_cfg()
    if enabled is None:
        del cfg["augmentation"]["color"]["enabled"]
    else:
        cfg["augmentation"]["color"]["enabled"] = enabled
    with pytest.raises(ValueError, match=r"embedding\.augmentation\.color.*bool 'enabled'"):
        parse_image_augmentation_cfg(cfg)


def test_parse_rejects_missing_param_when_enabled():
    cfg = _embedding_cfg()
    del cfg["augmentation"]["motion_blur"]["kernel_sizes"]
    with pytest.raises(ValueError, match=r"embedding\.augmentation\.motion_blur.*'kernel_sizes'"):
        parse_image_augmentation_cfg(cfg)


def test_parse_rejects_null_param():
    cfg = _embedding_cfg()
    cfg["augmentation"]["color"]["aug_prob"] = None
    with pytest.raises(
        ValueError, match=r"embedding\.augmentation\.color\.aug_prob must not be null"
    ):
        parse_image_augmentation_cfg(cfg)


@pytest.mark.parametrize(
    ("part", "param", "value", "match"),
    [
        ("color", "aug_prob", 1.5, r"aug_prob must be a probability in \[0, 1\], got 1\.5"),
        ("color", "aug_prob", -0.1, r"aug_prob must be a probability"),
        ("color", "aug_prob", True, r"aug_prob must be a probability"),
        ("color", "aug_prob", "0.5", r"aug_prob must be a probability"),
        ("motion_blur", "aug_prob", 2, r"aug_prob must be a probability"),
        ("color", "saturation_range", [0.5], r"saturation_range must be a \[lo, hi\] pair"),
        ("color", "contrast_range", 0.5, r"contrast_range must be a \[lo, hi\] pair"),
        ("color", "brightness_range", [0.85, "1.5"], r"brightness_range must be a \[lo, hi\] pair"),
        (
            "color",
            "hue_range",
            [-0.1, float("inf")],
            r"hue_range must be a \[lo, hi\] pair of finite",
        ),
        (
            "motion_blur",
            "kernel_sizes",
            [],
            r"kernel_sizes must be a non-empty list of odd integers >= 3, got \[\]",
        ),
        ("motion_blur", "kernel_sizes", [9, 8], r"kernel_sizes must be a non-empty list of odd"),
        ("motion_blur", "kernel_sizes", [1], r"kernel_sizes must be a non-empty list of odd"),
        ("motion_blur", "kernel_sizes", [9.0], r"kernel_sizes must be a non-empty list of odd"),
        ("motion_blur", "kernel_sizes", 9, r"kernel_sizes must be a non-empty list of odd"),
    ],
)
def test_parse_rejects_out_of_domain_value(part, param, value, match):
    cfg = _embedding_cfg()
    cfg["augmentation"][part][param] = value
    with pytest.raises(ValueError, match=rf"embedding\.augmentation\.{part}\.{match}"):
        parse_image_augmentation_cfg(cfg)


@pytest.mark.parametrize(
    ("param", "value", "match"),
    [
        ("max_pool", 0, r"max_pool must be an integer >= 1, got 0"),
        ("max_pool", 2.5, r"max_pool must be an integer >= 1"),
        ("max_pool", True, r"max_pool must be an integer >= 1"),
        ("aug_prob", 1.01, r"aug_prob must be a probability in \[0, 1\]"),
    ],
)
def test_parse_rejects_out_of_domain_background_value(tmp_path, param, value, match):
    cfg = _embedding_cfg(bg_dir=tmp_path)
    cfg["augmentation"]["background"][param] = value
    with pytest.raises(ValueError, match=rf"embedding\.augmentation\.background\.{match}"):
        parse_image_augmentation_cfg(cfg)


def test_parse_accepts_domain_boundaries(tmp_path):
    cfg = _embedding_cfg(bg_dir=_make_bg_dir(tmp_path, num_images=1, h=8, w=8))
    cfg["augmentation"]["color"]["aug_prob"] = 0
    cfg["augmentation"]["motion_blur"] = {"enabled": True, "aug_prob": 1, "kernel_sizes": [3]}
    cfg["augmentation"]["background"]["max_pool"] = 1

    parsed = parse_image_augmentation_cfg(cfg)

    assert parsed["color"]["aug_prob"] == 0
    assert parsed["motion_blur"] == {"aug_prob": 1, "kernel_sizes": [3]}
    assert parsed["background"]["max_pool"] == 1


def test_parse_allows_missing_params_when_disabled():
    cfg = _embedding_cfg()
    cfg["augmentation"]["motion_blur"] = {"enabled": False}
    assert parse_image_augmentation_cfg(cfg)["motion_blur"] is None


def test_parse_rejects_unknown_keys():
    cfg = _embedding_cfg()
    cfg["augmentation"]["background_dir"] = "/somewhere"
    with pytest.raises(
        ValueError, match=r"embedding\.augmentation has unknown key.*background_dir"
    ):
        parse_image_augmentation_cfg(cfg)

    cfg = _embedding_cfg()
    cfg["augmentation"]["background"]["bg_prob"] = 0.5
    with pytest.raises(
        ValueError, match=r"embedding\.augmentation\.background has unknown.*bg_prob"
    ):
        parse_image_augmentation_cfg(cfg)


def test_parse_uses_scope_in_messages():
    with pytest.raises(ValueError, match=r"agent\.embedding\.augmentation is required"):
        parse_image_augmentation_cfg({}, scope="agent.embedding")


def test_parse_rejects_relative_background_dir():
    cfg = _embedding_cfg(bg_dir="assets/voc_resized")
    with pytest.raises(ValueError, match=r"absolute path or pkg:<package>/<relpath>"):
        parse_image_augmentation_cfg(cfg)


def test_parse_rejects_bare_pkg_background_dir():
    # Nothing follows the colon, so the include resolver would not dispatch the
    # scheme and the value would resolve against the CWD.
    cfg = _embedding_cfg(bg_dir="pkg:")
    with pytest.raises(ValueError, match=r"absolute path or pkg:<package>/<relpath>.*got 'pkg:'"):
        parse_image_augmentation_cfg(cfg)


@pytest.mark.parametrize(
    "filenames", [[], ["bg_0.jpeg"], ["bg_0.JPG"]], ids=["empty", "jpeg-only", "JPG-only"]
)
def test_parse_rejects_background_dir_without_jpg(tmp_path, filenames):
    """A mounted-but-empty pool fails at parse time, on the learner too, not on the first frame."""
    for name in filenames:
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(tmp_path / name)
    cfg = _embedding_cfg(bg_dir=tmp_path)

    with pytest.raises(FileNotFoundError) as excinfo:
        parse_image_augmentation_cfg(cfg)

    message = str(excinfo.value)
    assert f"embedding.augmentation.background.dir={str(tmp_path)!r}" in message
    assert f"resolved to {tmp_path.resolve()}" in message
    assert "holds no *.jpg file" in message


def test_parse_rejects_nonexistent_background_dir_naming_raw_and_resolved():
    cfg = _embedding_cfg(bg_dir="pkg:dex_rl/no_such_assets")
    with pytest.raises(FileNotFoundError) as excinfo:
        parse_image_augmentation_cfg(cfg)
    message = str(excinfo.value)
    assert "pkg:dex_rl/no_such_assets" in message
    assert str(DEX_RL_PKG_DIR / "no_such_assets") in message
    assert "distillation assets mount" in message


def test_parse_rejects_unknown_package_in_background_dir():
    cfg = _embedding_cfg(bg_dir="pkg:no_such_package_xyz/voc")
    with pytest.raises(ValueError, match="no_such_package_xyz"):
        parse_image_augmentation_cfg(cfg)


def test_parse_resolves_pkg_background_dir(tmp_path, monkeypatch):
    pkg_dir = tmp_path / "bgpool_pkg_for_augmentation_tests"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    bg_dir = _make_bg_dir(pkg_dir, num_images=1, h=8, w=8)
    monkeypatch.syspath_prepend(str(tmp_path))

    parsed = parse_image_augmentation_cfg(
        _embedding_cfg(bg_dir="pkg:bgpool_pkg_for_augmentation_tests/voc")
    )

    assert parsed["background"] == {
        "dir": str(bg_dir.resolve()),
        "aug_prob": 0.5,
        "max_pool": 500,
    }
    assert parsed["color"] == COLOR_CFG
    assert parsed["motion_blur"] == BLUR_CFG


def test_parse_resolves_absolute_background_dir(tmp_path):
    bg_dir = _make_bg_dir(tmp_path, num_images=1, h=8, w=8)
    parsed = parse_image_augmentation_cfg(_embedding_cfg(bg_dir=bg_dir))
    assert parsed["background"]["dir"] == str(bg_dir.resolve())


def test_parse_all_disabled_gives_three_nones():
    cfg = {
        "augmentation": {
            "color": {"enabled": False},
            "motion_blur": {"enabled": False},
            "background": {"enabled": False},
        }
    }
    assert parse_image_augmentation_cfg(cfg) == {
        "color": None,
        "motion_blur": None,
        "background": None,
    }


def test_from_config_builds_only_enabled_parts(tmp_path, capsys):
    cfg = _embedding_cfg(bg_dir=_make_bg_dir(tmp_path))
    cfg["augmentation"]["motion_blur"] = {"enabled": False}
    aug = ImageAugmentation.from_config(parse_image_augmentation_cfg(cfg), num_envs=4, device="cpu")
    assert aug.background_enabled
    assert aug._color and not aug._blur
    assert "[vision] Image augmentation: color, background" in capsys.readouterr().out


# ==================================================================
# VisionObsTransform
# ==================================================================


def test_transform_background_enabled_requires_every_mask(tmp_path):
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path)))
    transform = VisionObsTransform(aug, ["img_left", "img_right"])
    obs = _make_obs()

    with pytest.raises(
        ValueError,
        match=r"mask_left.*mask_right.*enable_mask_augmentation.*observe_step.*reset frame.*horizon-end.*never transforms",
    ):
        transform(obs, masks=None)
    with pytest.raises(ValueError, match=r"\['mask_right'\].*background\.enabled: false"):
        transform(obs, masks={"mask_left": torch.ones(4, 1, 64, 128)})


def test_transform_background_enabled_passes_masks_through(tmp_path):
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path)))
    transform = VisionObsTransform(aug, ["img_left", "img_right"])
    obs = _make_obs()
    orig = {k: v.clone() for k, v in obs.items()}
    masks = {"mask_left": torch.ones(4, 1, 64, 128), "mask_right": torch.ones(4, 1, 64, 128)}

    result = transform(obs, masks=masks)

    assert not torch.allclose(result["img_left"], orig["img_left"], atol=1e-3)
    assert not torch.allclose(result["img_right"], orig["img_right"], atol=1e-3)
    assert torch.allclose(result["proprio"], orig["proprio"])


def test_transform_background_disabled_ignores_masks():
    transform = VisionObsTransform(_aug(), ["img_left", "img_right"])
    obs = _make_obs()
    orig = obs["img_left"].clone()

    with_masks = transform(obs, masks={"mask_left": torch.ones(4, 1, 64, 128)})
    without_masks = transform(obs, masks=None)

    assert torch.allclose(with_masks["img_left"], orig)
    assert torch.allclose(without_masks["img_left"], orig)


def test_transform_letterboxed_key_sizes_its_background_to_the_frame(tmp_path):
    aug = _aug(background=_bg_cfg(_make_bg_dir(tmp_path)))
    transform = VisionObsTransform(
        aug, ["img_left", "img_wrist"], frame_rows={"img_wrist": WRIST_ROWS}
    )
    obs = {"img_left": torch.rand(4, 3, 64, 128), "img_wrist": _letterboxed()}
    masks = {"mask_left": torch.ones(4, 1, 64, 128), "mask_wrist": torch.ones(4, 1, 44, 128)}

    result = transform(obs, masks=masks)

    assert aug._bg_buffers["img_left"].shape == (4, 3, 64, 128)
    assert aug._bg_buffers["img_wrist"].shape == (4, 3, 44, 128)
    torch.testing.assert_close(result["img_left"], aug._bg_buffers["img_left"])
    wrist = result["img_wrist"]
    torch.testing.assert_close(wrist[:, :, WRIST_ROWS], aug._bg_buffers["img_wrist"])
    assert torch.equal(wrist[:, :, :10], torch.zeros(4, 3, 10, 128))


def test_transform_raises_on_missing_vision_key():
    transform = VisionObsTransform(_aug(color=COLOR_CFG), ["img_left", "img_right"])
    with pytest.raises(ValueError, match="img_right"):
        transform({"img_left": torch.rand(4, 3, 8, 8)})


# ==================================================================
# DAgger assembly
# ==================================================================


def _build_transform(monkeypatch, algo_cfg, embedding, extras=None):
    monkeypatch.setattr("dex_rl.algos.dagger.build_teacher_cfg", lambda exp: ({}, []))
    monkeypatch.setattr(dagger_assembly, "load_policy", Mock(return_value=Mock()))
    monkeypatch.setattr("dex_rl.utils.checkpoint.load_run_config", lambda path: {"algo_cfg": {}})
    exp = SimpleNamespace(
        teacher_ckpt="teacher.pth",
        num_envs=4,
        algo_cfg=algo_cfg,
        embedding=embedding,
        env_info=SimpleNamespace(
            extras={} if extras is None else extras, obs_space_shapes=LEFT_WRIST_SHAPES
        ),
    )
    augmentation = dagger_assembly._parse_vision_augmentation(exp)
    _, _, obs_transform = dagger_assembly._build_teacher_and_transform(
        exp, "cpu", None, augmentation
    )
    return obs_transform


def test_assembly_requires_block_for_vision_keys(monkeypatch):
    with pytest.raises(ValueError, match=r"embedding\.augmentation is required"):
        _build_transform(monkeypatch, {"vision_obs_keys": ["img_left"]}, None)


def test_assembly_no_transform_when_all_disabled(monkeypatch):
    cfg = _embedding_cfg()
    cfg["augmentation"]["color"] = {"enabled": False}
    cfg["augmentation"]["motion_blur"] = {"enabled": False}
    assert _build_transform(monkeypatch, {"vision_obs_keys": ["img_left"]}, cfg) is None


def test_assembly_builds_transform_when_any_enabled(monkeypatch):
    transform = _build_transform(monkeypatch, {"vision_obs_keys": ["img_left"]}, _embedding_cfg())
    assert isinstance(transform, VisionObsTransform)
    assert transform.vision_keys == ["img_left"]
    assert not transform.image_aug.background_enabled


def test_assembly_no_vision_keys_skips_block(monkeypatch):
    assert _build_transform(monkeypatch, {}, None) is None


def test_assembly_hands_the_transform_the_envs_letterbox_rows(monkeypatch):
    extras = {"image_letterbox_rows": {"img_wrist": [10, 110], "img_other": [0, 5]}}
    transform = _build_transform(
        monkeypatch, {"vision_obs_keys": ["img_left", "img_wrist"]}, _embedding_cfg(), extras
    )
    assert transform.frame_rows == {"img_wrist": slice(10, 110)}


def test_assembly_without_letterbox_rows_gives_whole_images(monkeypatch):
    transform = _build_transform(monkeypatch, {"vision_obs_keys": ["img_left"]}, _embedding_cfg())
    assert transform.frame_rows == {}


def test_assembly_rejects_letterbox_rows_past_the_canvas(monkeypatch):
    extras = {"image_letterbox_rows": {"img_wrist": [10, 130]}}
    with pytest.raises(ValueError, match=r"'img_wrist'.*runs past the 120-row canvas"):
        _build_transform(
            monkeypatch, {"vision_obs_keys": ["img_left", "img_wrist"]}, _embedding_cfg(), extras
        )


def _assemble_algorithm(monkeypatch, algo_cfg, embedding, *, build_teacher):
    """Run the algorithm assembler up to ``DAgger.setup`` with the networks mocked out."""
    monkeypatch.setattr(dagger_assembly, "build_policy", Mock(return_value=Mock()))
    monkeypatch.setattr(dagger_assembly, "build_critic", Mock(return_value=None))
    monkeypatch.setattr("dex_rl.algos.dagger.build_teacher_cfg", lambda exp: ({}, []))
    monkeypatch.setattr(dagger_assembly, "load_policy", Mock(return_value=Mock()))
    setup = Mock()
    monkeypatch.setattr(dagger_assembly.DAgger, "setup", setup)
    exp = SimpleNamespace(
        env_info=SimpleNamespace(critic_obs_dim=0),
        device="cpu",
        num_envs=4,
        policy={},
        critic=None,
        teacher_ckpt="teacher.pth",
        algo_cfg=algo_cfg,
        embedding=embedding,
    )
    dagger_assembly.assemble_dagger_algorithm(
        exp=exp, dist_ctx=None, buffer=Mock(), build_teacher=build_teacher
    )
    return setup


@pytest.mark.parametrize("build_teacher", [True, False])
@pytest.mark.parametrize(
    ("algo_cfg", "embedding", "match"),
    [
        ({"vision_obs_keys": ["img_left"]}, None, r"embedding\.augmentation is required"),
        (
            {"vision_obs_keys": ["img_left"]},
            {"augmentation": {"color": {"enabled": True}}},
            r"embedding\.augmentation\.color requires an explicit 'aug_prob'",
        ),
    ],
)
def test_algorithm_assembly_validates_augmentation_on_both_teacher_paths(
    monkeypatch, build_teacher, algo_cfg, embedding, match
):
    # A dex_scale learner builds no live teacher; its config must still be
    # rejected exactly like the standalone (build_teacher=True) path rejects it.
    with pytest.raises(ValueError, match=match):
        _assemble_algorithm(monkeypatch, algo_cfg, embedding, build_teacher=build_teacher)


def test_algorithm_assembly_without_live_teacher_accepts_valid_block(monkeypatch):
    setup = _assemble_algorithm(
        monkeypatch, {"vision_obs_keys": ["img_left"]}, _embedding_cfg(), build_teacher=False
    )
    assert setup.call_args.kwargs["teacher"] is None
    assert setup.call_args.kwargs["obs_transform"] is None
