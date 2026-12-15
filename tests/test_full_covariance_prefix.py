"""Full Gaussian prefix scoring matches explicit marginals with bounded solves."""

import pytest
import torch
from torch import Tensor
from torch.distributions import MultivariateNormal, kl_divergence

from tests.test_action_chunking import _chunk_policy


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("recurrent", [False, True])
def test_full_covariance_prefix_values_and_gradients(chunk_size: int, recurrent: bool) -> None:
    torch.manual_seed(17)
    action_dim = 2
    flat_dim = chunk_size * action_dim
    head = _chunk_policy(chunk_size, action_dim=action_dim, sigma_mode="predicted_full").action_head
    batch_shape = (2, chunk_size + 1) if recurrent else (chunk_size + 1,)
    event_shape = (action_dim,) if chunk_size == 1 else (chunk_size, action_dim)
    loc = torch.randn(*batch_shape, *event_shape, dtype=torch.float64, requires_grad=True)
    current_loc = torch.randn_like(loc, requires_grad=True)
    action = torch.randn_like(loc, requires_grad=True)
    scales = []
    for _ in range(2):
        raw = torch.randn(*batch_shape, flat_dim, flat_dim, dtype=torch.float64) * 0.2
        scale = raw.tril(-1) + raw.diagonal(dim1=-2, dim2=-1).exp().diag_embed()
        scales.append(scale.requires_grad_())
    reference_scale, current_scale = scales
    reference = {"loc": loc, "scale_tril": reference_scale}
    current = {"loc": current_loc, "scale_tril": current_scale}
    lengths = torch.arange(chunk_size + 1).expand(batch_shape)
    mask = torch.arange(chunk_size) < lengths.unsqueeze(-1)
    if chunk_size == 1:
        mask = mask.squeeze(-1)
    statistics = head.action_statistics_from_params(reference, action, mask)
    actual = (
        statistics["log_prob"],
        statistics["entropy"],
        head.kl_from_params(reference, current, mask),
    )
    torch.testing.assert_close(
        head.action_log_prob_from_params(reference, action, mask), statistics["log_prob"]
    )

    flat_loc = loc.view(-1, flat_dim)
    flat_current_loc = current_loc.view(-1, flat_dim)
    flat_action = action.view(-1, flat_dim)
    flat_reference_scale = reference_scale.view(-1, flat_dim, flat_dim)
    flat_current_scale = current_scale.view(-1, flat_dim, flat_dim)
    expected_rows: list[tuple[Tensor, Tensor, Tensor]] = []
    for row in range(flat_loc.shape[0]):
        prefix_dim = (row % (chunk_size + 1)) * action_dim
        if prefix_dim == 0:
            zero = loc.new_zeros(())
            expected_rows.append((zero, zero, zero))
            continue
        reference_dist = MultivariateNormal(
            flat_loc[row, :prefix_dim],
            scale_tril=flat_reference_scale[row, :prefix_dim, :prefix_dim],
        )
        current_dist = MultivariateNormal(
            flat_current_loc[row, :prefix_dim],
            scale_tril=flat_current_scale[row, :prefix_dim, :prefix_dim],
        )
        expected_rows.append(
            (
                reference_dist.log_prob(flat_action[row, :prefix_dim]),
                reference_dist.entropy(),
                kl_divergence(reference_dist, current_dist),
            )
        )
    parameters = (loc, current_loc, reference_scale, current_scale, action)
    for index, observed in enumerate(actual):
        expected = torch.stack([row[index] for row in expected_rows]).view(batch_shape)
        torch.testing.assert_close(observed, expected)
        observed_grads = torch.autograd.grad(
            observed.sum(), parameters, retain_graph=True, allow_unused=True
        )
        expected_grads = torch.autograd.grad(
            expected.sum(), parameters, retain_graph=True, allow_unused=True
        )
        for observed_grad, expected_grad in zip(observed_grads, expected_grads, strict=True):
            if expected_grad is None:
                assert observed_grad is None
            else:
                torch.testing.assert_close(observed_grad, expected_grad)


@pytest.mark.parametrize("operation, max_solves", [("statistics", 1), ("log_prob", 1), ("kl", 2)])
def test_full_covariance_prefix_uses_bounded_solves(
    monkeypatch: pytest.MonkeyPatch, operation: str, max_solves: int
) -> None:
    chunk_size, action_dim = 4, 2
    head = _chunk_policy(chunk_size, action_dim=action_dim, sigma_mode="predicted_full").action_head
    loc = torch.zeros(2, chunk_size, action_dim)
    reference = {"loc": loc, "scale_tril": torch.eye(chunk_size * action_dim).expand(2, -1, -1)}
    current = {"loc": loc + 0.1, "scale_tril": reference["scale_tril"] * 1.1}
    mask = torch.tensor([[True, False, False, False], [True, True, True, True]])
    solve = torch.linalg.solve_triangular
    calls = 0

    def count_solve(
        matrix: Tensor,
        rhs: Tensor,
        *,
        upper: bool,
        left: bool = True,
        unitriangular: bool = False,
        out: Tensor | None = None,
    ) -> Tensor:
        nonlocal calls
        calls += 1
        return solve(matrix, rhs, upper=upper, left=left, unitriangular=unitriangular, out=out)

    monkeypatch.setattr(torch.linalg, "solve_triangular", count_solve)
    if operation == "statistics":
        head.action_statistics_from_params(reference, loc, mask)
    elif operation == "log_prob":
        head.action_log_prob_from_params(reference, loc, mask)
    elif operation == "kl":
        head.kl_from_params(reference, current, mask)
    else:
        raise AssertionError(operation)
    assert calls <= max_solves
