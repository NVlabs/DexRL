"""Checkpoint-boundary conversion of the packed SAPG head layout."""

from __future__ import annotations

import copy
from typing import Any

from neural_blocks.core.spec import bus_keys


def migrate_policy_config(policy_cfg: dict[str, Any]) -> dict[str, Any]:
    """Convert the recorded packed-head wiring without changing Gaussian parameters."""
    graph = policy_cfg["graph"]
    legacy_heads = [
        name for name, block in graph.items() if block["type"] == "SapgGaussianActionHeadBlock"
    ]
    if not legacy_heads and "raw_obs_keys" not in policy_cfg:
        return policy_cfg
    result = copy.deepcopy(policy_cfg)
    graph = result["graph"]
    providers: dict[str, dict[str, Any]] = {}
    for name in legacy_heads:
        head = graph[name]
        if (
            head["sigma_mode"] != "free"
            or head["mean_activation"] != "none"
            or head.get("squash", "none") != "none"
        ):
            raise ValueError(
                "Legacy SAPG heads require an unsquashed coefficient-conditioned free sigma"
            )
        embedding_key = head["inputs"]["emb"]
        sources = []
        for block in graph.values():
            outputs = block["outputs"]
            output_keys = outputs.values() if isinstance(outputs, dict) else outputs
            if embedding_key in output_keys:
                sources.append(block)
        if (
            len(sources) != 1
            or sources[0]["type"] != "ConcatBlock"
            or len(sources[0]["inputs"]) != 2
        ):
            raise ValueError(
                "Legacy SAPG action embeddings must concatenate the trunk and coefficient"
            )
        features, coefficient = sources[0]["inputs"]
        lookup = f"{name}_log_std"
        if lookup in graph:
            raise ValueError(f"Legacy SAPG migration would overwrite graph block {lookup!r}")
        providers[lookup] = {
            "type": "SapgCoefficientLogStdBlock",
            "coefficient_ids": head.pop("coefficient_ids"),
            "action_dim": head["action_dim"],
            "log_std_init": head["log_std_init"],
            "inputs": {"coefficient": coefficient},
            "outputs": {"log_std": lookup},
        }
        head.update(
            type="GaussianActionHeadBlock",
            sigma_mode="external_diagonal",
            input_dim=head["input_dim"] - 1,
            log_std_init=0.0,
            log_std_bounds=[float("-inf"), float("inf")],
            log_std_mode="clamp",
        )
        head["inputs"] = {**head["inputs"], "emb": features, "log_std": lookup}
        head["predict_inputs"] = {"emb": features, "log_std": lookup}
    result["graph"] = {**providers, **graph}
    if "raw_obs_keys" in result:
        if "input_preparation" in result:
            raise ValueError("Legacy raw_obs_keys and input_preparation cannot both be specified")
        result["input_preparation"] = {
            "packed_key": "obs",
            "source_keys": result.pop("raw_obs_keys"),
            "clip": result.pop("raw_obs_clip"),
            "default_inputs": {"sapg_coefficient": result.pop("evaluation_coefficient_id")},
        }
        recurrent = result.pop("recurrent_block")
        if recurrent not in graph:
            raise ValueError(f"Legacy SAPG recurrent block {recurrent!r} is absent")
        features = {graph[name]["inputs"]["emb"] for name in legacy_heads}
        if not features <= bus_keys(graph[recurrent]["outputs"]):
            raise ValueError("Legacy SAPG recurrent declaration does not feed the action head")
    return result
