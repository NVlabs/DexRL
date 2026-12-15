"""The block preset is the single source of a block's defaults: every dataclass field with a
default is spelled in the preset, so the _include'd dict (and the saved dex_rl_exp.yaml) records
the effective architecture rather than relying on a default the yaml never mentions. Enforced for
every registered block that ships a preset (all of them, see test_every_registered_block_has_a_preset)."""
import dataclasses
from pathlib import Path

import pytest
import yaml

import dex_rl.algos.sapg.models  # noqa: F401  registers the SAPG blocks
import dex_rl.nn.blocks  # noqa: F401  registers the block library
from neural_blocks import BLOCKS, BlockConfig

PRESETS = Path(__file__).resolve().parents[1] / "configs" / "blocks"
# dex-rl's own blocks (neural-networks registers its generic blocks in the same registry)
DEX_RL_BLOCKS = {name: cls for name, cls in BLOCKS.items() if cls.__module__.startswith("dex_rl.")}
# BlockConfig's own fields (wiring, checkpoint seams, freeze): the preset spells the wiring
# as ??? per use site; the rest are block-generic, not the block's architecture
WIRING = {f.name for f in dataclasses.fields(BlockConfig)} | {"type"}
# defaulted fields a preset deliberately leaves out, with the reason
EXCLUDED = {
    # single source: the encoder's TOKENS_PER_VIEW (test_multiview_blocks pins the preset without it)
    "MultiviewFusionBlock": {"tokens_per_view"},
}


def _presets() -> dict:
    out = {}
    for path in sorted(PRESETS.rglob("*.yaml")):
        preset = yaml.safe_load(path.read_text())
        out.setdefault(preset["type"], []).append((path, preset))
    return out


def test_every_registered_block_has_a_preset():
    missing = sorted(set(DEX_RL_BLOCKS) - set(_presets()))
    assert not missing, f"registered blocks without a configs/blocks preset: {missing}"


@pytest.mark.parametrize("block_type", sorted(DEX_RL_BLOCKS))
def test_every_defaulted_field_is_spelled_in_the_preset(block_type):
    config_cls = DEX_RL_BLOCKS[block_type].config_cls
    fields = {f.name for f in dataclasses.fields(config_cls)}
    defaulted = {
        f.name for f in dataclasses.fields(config_cls)
        if (f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING)
        and f.name not in WIRING
    } - EXCLUDED.get(block_type, set())
    for path, preset in _presets()[block_type]:
        missing = sorted(defaulted - set(preset))
        assert not missing, f"{path.name} omits defaulted fields {missing}"
        unknown = sorted(set(preset) - fields - {"type"})
        assert not unknown, f"{path.name} names fields the dataclass lacks: {unknown}"
        # the preset's values are the dataclass defaults (a drift here is two sources of truth)
        for f in dataclasses.fields(config_cls):
            if f.name in preset and f.name not in WIRING and preset[f.name] != "???":
                default = (f.default if f.default is not dataclasses.MISSING
                           else f.default_factory() if f.default_factory is not dataclasses.MISSING else "???")
                if default != "???":
                    value = preset[f.name]
                    value = tuple(value) if isinstance(value, list) and isinstance(default, tuple) else value
                    if isinstance(default, float) and isinstance(value, (int, float)) and default != default:
                        continue                                                            # NaN default
                    assert value == default or (isinstance(default, float) and value == pytest.approx(default)), \
                        f"{path.name}: {f.name} is {value!r} in the preset, {default!r} on the dataclass"
