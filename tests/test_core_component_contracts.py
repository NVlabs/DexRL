"""Custom algorithms and policies need only the public core contracts."""

import pytest
import torch
from torch import Tensor

from dex_rl.core.algorithm import Algorithm
from dex_rl.core.policy import Policy
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.core.types import TensorSpec
from dex_rl.utils.checkpoint import load_policy_weights, value_statistics_keys
from dex_rl.utils.running_norm import RunningNorm


class _Policy(Policy):
    """A policy with no graph model or distribution-parameter snapshots."""

    def __init__(self) -> None:
        super().__init__()
        self.obs_keys = ["obs"]
        self.obs_specs = {"obs": TensorSpec("obs", (2,))}
        self.predict_bus_specs = {"action": TensorSpec("action", (1,))}

    @property
    def action_head(self) -> None:
        return None

    def forward(self, bus: dict[str, Tensor]) -> dict[str, Tensor]:
        action = bus["obs"][:, :1] * 2
        return {"action": action, "log_prob": action[:, 0] * 0, "snapshot": action + 1}

    def predict(self, bus: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.forward(bus)


class _SnapshotPolicy(_Policy):
    def dist_param_keys(self) -> tuple[str, ...]:
        return ("snapshot",)




class _Algorithm(Algorithm):
    def update(self) -> dict[str, float]:
        return {"loss": 0.0}


@pytest.mark.parametrize("policy_type", [_Policy, _SnapshotPolicy])
def test_rollout_accepts_core_policy_without_a_graph(policy_type: type[Policy]) -> None:
    rollout = RolloutPolicy(policy_type())
    observations = {"obs": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}

    record = rollout.act(observations)

    torch.testing.assert_close(record.action, torch.tensor([[2.0], [6.0]]))
    assert record.value is None
    if policy_type is _SnapshotPolicy:
        torch.testing.assert_close(record.extras["snapshot"], record.action + 1)
    else:
        assert record.extras == {}




def test_a_core_policy_declares_its_value_statistics_and_loads_its_own_weights() -> None:
    """The value-statistics interface is the base contract: a policy without a value head has
    none, one with the pooled normalizer has exactly its keys, and the weights-only loaders ask
    the policy instead of a graph-backed property."""
    policy = _Policy()
    load_policy_weights(policy, policy.state_dict())
    assert value_statistics_keys(policy, policy.state_dict()) == []

    policy.set_value_normalizer(RunningNorm((1,), clip=5.0, initial_count=1.0))
    state = policy.state_dict()
    pooled = [key for key in state if key.startswith("_value_norm_module.")]
    assert pooled and value_statistics_keys(policy, state) == pooled
    load_policy_weights(policy, state)


def test_minimal_algorithm_declares_optional_host_capabilities() -> None:
    algorithm = _Algorithm()

    assert algorithm.update() == {"loss": 0.0}
    assert algorithm.optimizers() == {}
    assert algorithm.validate_external_collection() is None
    with pytest.raises(NotImplementedError, match="checkpoint"):
        algorithm.checkpoint_state()
    with pytest.raises(NotImplementedError, match="checkpoint"):
        algorithm.restore_checkpoint({})
