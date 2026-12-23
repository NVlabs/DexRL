# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.
"""dex_rl package with setuptools.

Code lives under ``src/`` and installs two top-level packages:

- ``dex_rl``        — the library (algorithms, models, utils, ...).
- ``neural_blocks`` — the block-graph framework dex_rl builds on.

The repo-root ``configs/`` tree (per-task YAML data) is not installed: dex-rl is
installed from its source checkout, and ``dex_rl.config_data.config_root()`` reads
``<checkout>/configs``.
"""

#
# References:
# * https://setuptools.pypa.io/en/latest/setuptools.html#setup-cfg-only-projects

# Third Party
import setuptools

setuptools.setup(
    name="dex_rl",
    version="1.1.0",
    description="Modular reinforcement learning library for robotics",
    python_requires=">=3.11",
    license_files=["LICENSE", "NOTICE", "THIRD_PARTY.md", "licenses/torchvision/LICENSE"],
    install_requires=["numpy", "omegaconf", "PyYAML", "tensorboard", "torch"],
    package_dir={"": "src"},
    packages=setuptools.find_packages(
        where="src", include=["dex_rl", "dex_rl.*", "neural_blocks", "neural_blocks.*"]
    ),
    extras_require={
        "bench": ["matplotlib", "triton", "warp-lang"],
        "gym": ["gymnasium"],
        "language": ["accelerate", "filelock", "transformers>=5.17"],
        "logging": ["requests", "urllib3", "wandb"],
        "vision": ["Pillow", "torchvision", "warp-lang"],
    },
)
