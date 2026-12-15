"""A timeout bootstraps over the executed prefix, not the padded chunk."""

import pytest
import torch

from dex_rl.utils.returns import compute_gae


@pytest.mark.parametrize("elapsed_steps", [1, 2, 4])
def test_timeout_bootstrap_uses_elapsed_control_steps(elapsed_steps: int) -> None:
    gamma = 0.9
    values = torch.tensor([[5.0, 5.0]])
    reward = sum(gamma**step for step in range(elapsed_steps))
    _, returns = compute_gae(
        values=values,
        rewards=torch.full_like(values, reward),
        dones=torch.zeros_like(values),
        terminal_value=torch.zeros(2),
        terminal_done=torch.ones(2),
        gamma=gamma**4,
        lam=0.95**4,
        truncated=torch.tensor([[True, False]]),
        truncation_discount=torch.full_like(values, gamma**elapsed_steps),
    )
    torch.testing.assert_close(returns, torch.tensor([[reward + gamma**elapsed_steps * 5, reward]]))
