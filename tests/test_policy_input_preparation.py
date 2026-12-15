"""Packing belongs at the environment boundary, before policy normalization."""

import torch
from dex_rl.utils.env import TrainingEnv
from dex_rl.utils.obs_config import ObsConfig


def test_packing_is_opt_in_and_keeps_declared_order():
    raw = {"right": torch.full((2, 2), -20.0), "left": torch.full((2, 2), 20.0)}
    named, _ = ObsConfig(policy_keys=["left", "right"]).extract(raw)
    assert set(named) == {"left", "right"}
    packed, _ = ObsConfig(policy_keys=["left", "right"], pack_policy_obs=True).extract(raw)
    torch.testing.assert_close(
        packed["obs"], torch.tensor([[20.0, 20.0, -20.0, -20.0]]).expand(2, -1)
    )


def test_packed_live_and_final_observations_share_raw_clipping():
    class Env:
        def reset(self):
            return {"left": torch.full((2, 2), 20.0), "right": torch.full((2, 2), -20.0)}, {}

        def step(self, action):
            obs, _ = self.reset()
            return (
                obs,
                torch.ones(2),
                torch.ones(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool),
                {"final_obs": obs},
            )

    env = TrainingEnv(
        Env(),
        obs_groups={"obs": ["left", "right"]},
        pack_policy_obs=True,
        clip_obs=10.0,
        final_keys=["obs"],
    )
    initial, _ = env.reset()
    obs, _, _, _, info = env.step(torch.zeros(2, 1))
    torch.testing.assert_close(initial["obs"], obs["obs"])
    torch.testing.assert_close(info["fields"]["final_obs"], obs["obs"])
    assert obs["obs"].abs().max() == 10
