# Third-party software notices

The root `LICENSE` governs NVIDIA-authored work. The portions identified below
retain their upstream terms.

## Torchvision HSV conversion

`_rgb_to_hsv` and `_hsv_to_rgb` in
`src/dex_rl/utils/image_augmentation.py` are adapted from torchvision internals,
as recorded by their source comment. They retain the BSD-3-Clause terms and
copyright notice reproduced in `licenses/torchvision/LICENSE` and `NOTICE`.

The comparison reference is torchvision v0.20.1, commit
`3ac97aa9120137381ed1060f37237e44485ac2aa`,
[`torchvision/transforms/_functional_tensor.py`](https://github.com/pytorch/vision/blob/3ac97aa9120137381ed1060f37237e44485ac2aa/torchvision/transforms/_functional_tensor.py),
functions `_rgb2hsv` and `_hsv2rgb`, and its
[`LICENSE`](https://github.com/pytorch/vision/blob/3ac97aa9120137381ed1060f37237e44485ac2aa/LICENSE).
The original imported revision is not recorded; this reference does not identify
it. NVIDIA changes include renamed helpers, combined min/max reduction,
in-place tensor operations and selector broadcasting.

The upstream `_rgb2hsv` implementation cites
[Pillow's `src/libImaging/Convert.c`](https://github.com/python-pillow/Pillow/blob/4174d4267616897df3746d315d5a2d0f82c656ee/src/libImaging/Convert.c#L330);
that source reference is retained here.

These copied helpers are distinct from the optional torchvision Python package
installed by the `vision` extra. The package is obtained separately by the user.
