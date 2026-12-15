"""Small self-contained SAPG configuration shared by the SAPG tests."""

from __future__ import annotations

import copy

import torch

OBS_DIM, CRITIC_OBS_DIM, ACTION_DIM = 22, 26, 3
RAW_OBS_KEYS = ["proprio", "extra"]
RAW_OBS_DIMS = {"proprio": 14, "extra": 8}
COEFFICIENT_IDS = torch.linspace(50.0, 0.0, 32).tolist()
PLANNER = {"type": "dex_rl.algos.sapg.primitives.SapgMinibatchPlanner"}


def _embedding(inputs: str) -> dict:
    return {
        "type": "SapgCoefficientEmbeddingBlock",
        "coefficient_ids": COEFFICIENT_IDS,
        "embedding_dim": 4,
        "inputs": {"coefficient": inputs},
        "outputs": {"embedding": "coefficient_emb"},
    }


def sapg_cfg(num_envs: int = 64, world_size: int = 1) -> dict:
    """Return a resolved dex-rl config dict for the ``sapg`` algorithm."""
    from scripts._migration.convert_sapg_checkpoint import convert_config
    return convert_config(copy.deepcopy(
        {
            "algorithm": "sapg",
            "obs_dim": OBS_DIM,
            "critic_obs_dim": CRITIC_OBS_DIM,
            "action_dim": ACTION_DIM,
            "num_envs": num_envs,
            "rollout_horizon": 16,
            "clip_actions": 1.0,
            "save_interval": 500,
            "save_best": False,
            "save_keep_last": 0,
            "buffer": {
                "capacity_slots": num_envs,
                "batch_slots": num_envs,
                "learner_read": "zero_copy",
                "window_mode": "default",
            },
            "algo_cfg": {
                "optimizer": {"type": "torch.optim.Adam", "lr": 1.0e-4, "eps": 1.0e-8},
                "num_updates": 10,
                "num_epochs": 2,
                "minibatch_size": 128,
                "gamma": 0.99,
                "lam": 0.95,
                "clip_eps": 0.1,
                "clip_value": True,
                "value_coef": 2.0,
                "entropy_coef": 0.0,
                "bounds_loss_coef": 1.0e-4,
                "bound_loss_type": "bound",
                "max_grad_norm": 1.0,
                "seq_length": 16,
                "shuffle_data": False,
                "amp": False,
                "nan_guard": True,
                "planner": PLANNER,
                "normalization": {
                    "obs": {"enabled": True, "clip": 5.0, "ignore_keys": ["sapg_coefficient"]},
                    "reward": {"enabled": True, "mode": "scalar", "scale": 0.01},
                    "value": {
                        "enabled": True,
                        "mode": "running",
                        "clip": 5.0,
                        "update_from": "values_and_returns",
                    },
                    "advantage": {"enabled": True, "scope": "rollout", "cross_rank": world_size > 1},
                },
                "sapg": {
                    "block_size": 2,
                    "expected_world_size": world_size,
                    "embedding_dim": 4,
                    "entropy_coefficient_scale": 0.002,
                    "off_policy_ratio": 1,
                    "xrank": world_size > 1,
                    "raw_obs_clip": 10.0,
                    "coefficient_ids": COEFFICIENT_IDS,
                },
            },
            "policy": {
                "recurrent_block": "encoder",
                "raw_obs_clip": 10.0,
                "evaluation_coefficient_id": 0.0,
                "raw_obs_keys": RAW_OBS_KEYS,
                "obs_specs": {
                    "obs": {"shape": [OBS_DIM], "dtype": "float32"},
                    "sapg_coefficient": {"shape": [1], "dtype": "float32"},
                },
                "graph": {
                    "coefficient_embedding": _embedding("sapg_coefficient"),
                    "fuse": {
                        "type": "ConcatBlock", "concat_dim": -1,
                        "inputs": ["obs", "coefficient_emb"],
                        "outputs": ["encoder_input"],
                    },
                    "encoder": {
                        "type": "LSTMEncoderBlock", "lstm_layers": 1, "activation": "elu",
                        "layer_norm": True, "before_mlp": True, "concat_input": False, "concat_output": False,
                        "input_dim": OBS_DIM + 4,
                        "lstm_units": 8,
                        "mlp_units": [16, 8],
                        "inputs": {"x": "encoder_input", "dones": "_dones"},
                        "predict_inputs": {"x": "encoder_input"},
                        "outputs": {"embedding": "hidden"},
                    },
                    "action_condition": {
                        "type": "ConcatBlock", "concat_dim": -1,
                        "inputs": ["hidden", "sapg_coefficient"],
                        "outputs": ["action_emb"],
                    },
                    "action_head": {
                        "type": "SapgGaussianActionHeadBlock", "log_std_init": 0.0, "mean_activation": "none",
                        "mean_init": "default", "sigma_mode": "free", "fixed_sigma": None,
                        "log_std_bounds": [float("-inf"), float("inf")], "log_std_mode": "clamp", "squash": "none",
                        "action_bounds": [-1.0, 1.0], "tanh_loc": False, "noise_clip": None,
                        "input_dim": 9,
                        "action_dim": ACTION_DIM,
                        "coefficient_ids": COEFFICIENT_IDS,
                        "sampling_mode": "icdf",
                        "inputs": {"emb": "action_emb", "action": "action"},
                        "outputs": {
                            "loc": "loc", "scale": "scale", "log_prob": "log_prob", "entropy": "entropy",
                        },
                        "predict_inputs": {"emb": "action_emb"},
                        "predict_outputs": {
                            "loc": "loc", "scale": "scale", "log_prob": "log_prob",
                            "entropy": "entropy", "action": "action", "mode": "mode",
                        },
                    },
                    "value_head": {
                        "type": "LinearValueHeadBlock",
                        "input_dim": 8,
                        "inputs": {"emb": "hidden"},
                        "outputs": {"value": "value"},
                    },
                },
            },
            "critic": {
                "optimizer": {"type": "torch.optim.Adam", "lr": 1.0e-4, "eps": 1.0e-8},
                "num_epochs": 2,
                "minibatch_size": 128,
                "normalize_input": True,
                "clip_value": True,
                                "shuffle_data": False,
                "amp": False,
                "planner": PLANNER,
                "obs_specs": {"critic_obs": {"shape": [CRITIC_OBS_DIM], "dtype": "float32"},
                              "sapg_coefficient": {"shape": [1], "dtype": "float32"}},
                "graph": {
                    "features": {
                        "type": "SapgSliceBlock", "start": 0, "stop": CRITIC_OBS_DIM,
                        "inputs": {"x": "critic_obs"}, "outputs": ["features"],
                    },
                    "coefficient_embedding": _embedding("sapg_coefficient"),
                    "encoder": {
                        "type": "MLPEncoderBlock", "activation": "elu", "interlayer_norm": False, "first_activation": None,
                        "input_dim": CRITIC_OBS_DIM + 4,
                        "hidden_dims": [16, 8],
                        "inputs": ["features", "coefficient_emb"],
                        "outputs": {"embedding": "hidden"},
                    },
                    "value_head": {
                        "type": "LinearValueHeadBlock",
                        "input_dim": 8,
                        "inputs": {"emb": "hidden"},
                        "outputs": {"value": "value"},
                    },
                },
            },
            "obs_groups": {"obs": RAW_OBS_KEYS, "states": [*RAW_OBS_KEYS, "privileged"]},
        }
    ))


class RandomEnv:
    observation_space = None
    action_space = None

    def __init__(self, n: int):
        self.num_envs = n
        self.step_count = 0

    def observations(self) -> dict[str, torch.Tensor]:
        return {
            "obs": torch.randn(self.num_envs, OBS_DIM),
            "critic_obs": torch.randn(self.num_envs, CRITIC_OBS_DIM),
        }

    def reset(self):
        return self.observations(), {}

    def step(self, action):
        self.step_count += 1
        done = torch.arange(self.num_envs).remainder(7) == self.step_count % 7
        return self.observations(), torch.ones(self.num_envs), done, torch.zeros_like(done), {}
