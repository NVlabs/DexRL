"""One-time SAPG format conversion. Never imported by training or playback.

Usage: python -m scripts._migration.convert_sapg_checkpoint SOURCE CONFIG OUTPUT_DIR
Original artifacts are retained. Exports are warm-start/inference artifacts, not
trajectory-equivalent resumes across the corrected donor estimator.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
import yaml

from neural_blocks.utils.yaml_load import load_yaml
from scripts._migration.sapg_legacy import migrate_policy_config


def _validate_coefficient_order(ids: torch.Tensor) -> None:
    """Reject legacy tables whose row identity differs from the native ladder."""
    if (
        ids.ndim != 1
        or ids.numel() < 1
        or not torch.equal(ids, torch.linspace(50, 0, ids.numel(), device=ids.device))
    ):
        raise ValueError("Legacy coefficient row order must equal linspace(50, 0, K)")


def convert_config(config: dict) -> dict:
    """Convert a resolved native configuration into the integer-input layout."""
    result = copy.deepcopy(config)
    policy = migrate_policy_config(result["policy"])
    prep = policy.pop("input_preparation", None)
    if prep:
        result["obs_groups"] = {**result.get("obs_groups", {}), "obs": prep["source_keys"]}
        result["clip_observations"] = prep["clip"]
    result.setdefault("clip_observations", 10.0)
    result["pack_policy_obs"] = True
    result["policy"] = policy
    sapg = result["algo_cfg"]["sapg"]
    sapg.pop("raw_obs_clip", None)
    sapg.pop("episode_metric_window", None)
    critic = result.get("critic", {})
    if critic.pop("init_from_policy", False):
        result["init_components"] = ["policy", "critic", "value_normalizer"]
    if critic and "sapg_coefficient" not in critic.get("obs_specs", {}):
        graph = critic["graph"]
        slices = [
            name
            for name, block in graph.items()
            if block.get("type") == "SapgSliceBlock"
            and "sapg_coefficient"
            in (
                block.get("outputs", {}).values()
                if isinstance(block.get("outputs"), dict)
                else block.get("outputs", [])
            )
        ]
        if len(slices) != 1:
            raise ValueError("Legacy critic requires one explicit coefficient slice")
        width = graph.pop(slices[0])["start"]
        critic["obs_specs"]["critic_obs"]["shape"] = [width]
        critic["obs_specs"]["sapg_coefficient"] = {"shape": [1], "dtype": "int64"}
    for section in (policy, critic):
        specs = section.get("obs_specs", {})
        if "sapg_coefficient" in specs:
            specs["sapg_coefficient"]["dtype"] = "int64"
        for block in section.get("graph", {}).values():
            if block.get("type") in ("SapgCoefficientEmbeddingBlock", "SapgCoefficientLogStdBlock"):
                ids = block.pop("coefficient_ids", None)
                if ids is not None:
                    _validate_coefficient_order(torch.as_tensor(ids))
                    block["num_blocks"] = len(ids)

    def rename(value):
        if isinstance(value, dict):
            return {
                ("action_head_log_std" if key == "action_log_std" else key): rename(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [rename(item) for item in value]
        return "action_head_log_std" if value == "action_log_std" else value

    converted = rename(result)
    assert isinstance(converted, dict)
    return converted


def convert_state(state: dict) -> dict:
    """Relocate parameters without changing row order or any tensor values."""
    result = {}
    packed_heads = {
        key.split(".coefficient_log_std.")[0] for key in state if ".coefficient_log_std." in key
    }
    for key, value in state.items():
        if key.endswith(".coefficient_ids"):
            _validate_coefficient_order(value)
            continue
        if key.endswith(".passthrough_tail"):
            continue
        if key.endswith(".log_std") and key[: -len(".log_std")] in packed_heads:
            continue
        new = key.replace(".coefficient_log_std.log_std", "_log_std.table.weight")
        new = new.replace(".action_log_std.", ".action_head_log_std.")
        new = new.replace(".table.embedding", ".table.weight").replace(
            ".table.log_std", ".table.weight"
        )
        if new in result:
            raise ValueError(f"Conflicting old and new state keys: {new}")
        result[new] = value
    return result


def convert_checkpoint(state: dict) -> dict:
    """Export native model state without misleading cross-estimator resume state."""
    result = copy.deepcopy(state)
    for key in ("policy", "critic", "priv_critic", "value_normalizer"):
        if key in result:
            result[key] = convert_state(result[key])
    # Optimizer parameter indices depended on the removed free-sigma parameter.
    # These exports deliberately have no resume contract or optimizer states.
    for key in (
        "optimizer",
        "critic_optimizer",
        "priv_critic_optimizer",
        "sapg_contract",
        "grad_scaler",
        "sapg_actor_scaler",
        "sapg_process_rng",
        "sapg_rank_rng",
        "lr",
        "update_count",
        "priv_critic_update_count",
        "update",
    ):
        result.pop(key, None)
    result["sapg_export"] = {"format_version": 2, "warm_start_only": True}
    return result


def main() -> None:
    """Write a separate export, validate both models, and record content digests."""
    from dex_rl.algos.sapg import SAPG
    from dex_rl.models.factory import load_critic

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = convert_config(load_yaml(str(args.config)))
    checkpoint = convert_checkpoint(torch.load(args.source, map_location="cpu", weights_only=True))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "nn").mkdir()
    destination = args.output / "nn" / args.source.name
    torch.save(checkpoint, destination)
    (args.output / "configs").mkdir()
    (args.output / "configs/dex_rl_exp.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    SAPG.load_policy(ckpt_path=str(destination), cfg=config, num_envs=1, device="cpu")
    if "priv_critic" in checkpoint:
        load_critic(
            str(destination),
            config["critic"],
            critic_obs_dim=config["critic_obs_dim"],
            num_envs=1,
            device="cpu",
        )
    receipt = {
        "source": str(args.source.resolve()),
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "format_version": 2,
        "warm_start_only": True,
    }
    (args.output / "conversion.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
