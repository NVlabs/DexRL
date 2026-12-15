"""Exercise the Ant tutorial's graph on synthetic CPU observations."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dex_rl import TrainingRunConfig
from dex_rl.models.build import build_policy_from_config
from dex_rl.utils.env import EnvInfo
from neural_blocks.utils.yaml_load import load_yaml


def main() -> None:
    """Resolve a recipe, build its policy and check both graph entry points."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()

    # These dimensions exercise interpolation; they do not describe an Isaac Lab task.
    batch_size, obs_dim, action_dim = 4, 12, 3
    experiment = TrainingRunConfig.from_dex_rl_cfg(
        load_yaml(args.config),
        task_id="GraphCheck-v0",
        algorithm="ppo",
        num_envs=batch_size,
        device="cpu",
    )
    experiment.set_env_info(
        EnvInfo(obs_dim=obs_dim, action_dim=action_dim, obs_space_shapes={"obs": (obs_dim,)})
    ).resolve_env_info()
    policy = build_policy_from_config(experiment.policy, num_envs=batch_size, device="cpu")
    policy.eval()

    observations = {"obs": torch.zeros(batch_size, obs_dim)}
    with torch.inference_mode():
        prediction = policy.predict(observations)
        scored = policy({**observations, "action": prediction["action"]})

    expected = {
        "action": (batch_size, action_dim),
        "log_prob": (batch_size,),
        "value": (batch_size,),
    }
    for key, shape in expected.items():
        value = prediction[key]
        assert value.shape == shape, (key, value.shape, shape)
        assert bool(torch.isfinite(value).all()), key
    torch.testing.assert_close(prediction["log_prob"], scored["log_prob"])
    torch.testing.assert_close(prediction["value"], scored["value"])
    print("CPU graph check passed: action (4, 3), log_prob (4,), value (4,)")
    parameter_count = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Trainable policy parameters: {parameter_count:,}")


if __name__ == "__main__":
    main()
