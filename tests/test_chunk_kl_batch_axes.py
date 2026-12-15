"""KL reductions preserve sample axes for generic single-action distributions."""

from types import SimpleNamespace

import pytest
import torch
from torch import Tensor
from torch.distributions import Categorical, kl_divergence

from dex_rl.algos.losses.policy import BCLoss
from dex_rl.core.algorithm import Algorithm
from dex_rl.core.types import TensorSpec


class CategoricalHead:
    action_chunk_size = 1
    distribution_context_keys = ()
    dist_param_specs = [TensorSpec("logits", (3,))]

    def distribution_from_context(self, emb: Tensor, context: dict[str, Tensor]) -> Categorical:
        return Categorical(logits=emb, validate_args=False)

    def distribution_from_params(self, params: dict[str, Tensor]) -> Categorical:
        return Categorical(logits=params["logits"], validate_args=False)


@pytest.mark.parametrize("batch_shape", [(4,), (2, 4)])
def test_categorical_kl_keeps_batch_and_sequence_axes(batch_shape: tuple[int, ...]) -> None:
    head = CategoricalHead()
    current = torch.zeros(*batch_shape, 3)
    reference = torch.tensor([0.0, 1.0, 2.0]).expand_as(current)
    expected = kl_divergence(Categorical(logits=reference), Categorical(logits=current)).mean()
    loss = BCLoss(name="bc", weight=1.0, student_action_head=head, loss_type="kl")
    bc, _ = loss.compute(current, teacher_logits=reference)
    torch.testing.assert_close(bc, expected)
    monitored = Algorithm._compute_kl(
        SimpleNamespace(policy=SimpleNamespace(action_head=head)),
        {"logits": reference},
        torch.zeros(batch_shape),
        {"logits": current},
    )
    torch.testing.assert_close(monitored, expected)
