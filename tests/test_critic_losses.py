"""The critic's value term as a registered loss: the privileged critic registers ``ValueLoss``
without its reported metrics, which the policy's value loss already reports."""
import torch

from dex_rl.algos.losses.critic import ValueLoss

B = 12


def test_value_loss_without_reported_metrics_declares_and_returns_none():
    loss = ValueLoss(name="privileged_critic_value_loss", clip_value=False, report_metrics=False)
    assert loss.produces == () and ValueLoss(name="v").produces == ("value_mse", "explained_variance")
    v, r = torch.randn(B), torch.randn(B)
    scalar, metrics = loss.compute(value_new=v, returns=r)
    assert metrics == {} and torch.equal(scalar, torch.nn.functional.mse_loss(v, r))
