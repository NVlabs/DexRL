"""Auxiliary supervision averages usable predictions independently of chunk layout."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from dex_rl.algos.losses import AuxLoss, AuxLossConfig
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.metrics import MetricAccumulator


@pytest.mark.parametrize("chunk_size", [1, 2, 4])
@pytest.mark.parametrize("loss_type", ["l2", "mse", "l1", "huber"])
@pytest.mark.parametrize("masked", [False, True])
def test_auxiliary_mean_matches_unpacked_usable_predictions(
    chunk_size: int, loss_type: str, masked: bool
) -> None:
    values = torch.arange(1, 17, dtype=torch.float32).reshape(8, 2) / 4
    valid = (
        torch.tensor([True, False, True, True, False, False, False, False])
        if masked
        else torch.ones(8, dtype=torch.bool)
    )
    shape = (8, 2) if chunk_size == 1 else (8 // chunk_size, chunk_size, 2)
    pred = values.reshape(shape).clone().requires_grad_()
    target = torch.zeros_like(pred)
    target[~valid.reshape(shape[:-1])] = float("nan")
    config = [AuxLossConfig("pred", "target", loss_type=loss_type, loss_coef=1.7)]
    reference_pred = values.clone().requires_grad_()
    reference = AuxLoss(config, name="reference")
    expected, _ = reference.compute(
        pred=reference_pred[valid], target=torch.zeros_like(values[valid])
    )
    loss = AuxLoss(config, name="aux", mask_key="valid")
    actual, _ = loss.compute(pred=pred, target=target, valid=valid.reshape(shape[:-1]))
    expected.backward()
    actual.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(pred.grad.reshape(8, 2), reference_pred.grad)


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("loss_type", ["l2", "mse", "l1", "huber"])
def test_entirely_invalid_auxiliary_batch_has_zero_gradients_and_no_statistics(
    chunk_size: int, loss_type: str
) -> None:
    shape = (4, 2) if chunk_size == 1 else (1, chunk_size, 2)
    loss = AuxLoss(
        [AuxLossConfig("pred", "target", loss_type=loss_type, normalize=True)],
        name="aux",
        mask_key="valid",
    )
    pred = torch.full(shape, float("nan"), requires_grad=True)
    target = torch.full_like(pred, float("nan"))
    value, _ = loss.compute(
        pred=pred, target=target, valid=torch.zeros(shape[:-1], dtype=torch.bool)
    )
    value.backward()
    torch.testing.assert_close(value, torch.tensor(0.0))
    torch.testing.assert_close(pred.grad, torch.zeros_like(pred))
    # A subsequent usable batch must normalize exactly as a fresh estimator.
    usable = torch.arange(8, dtype=torch.float32).reshape(shape)
    valid = torch.ones(shape[:-1], dtype=torch.bool)
    actual, _ = loss.compute(pred=torch.zeros_like(usable), target=usable, valid=valid)
    fresh = AuxLoss(loss.specs, name="reference", mask_key="valid")
    expected, _ = fresh.compute(pred=torch.zeros_like(usable), target=usable, valid=valid)
    torch.testing.assert_close(actual, expected)


def _check_distributed_aux(
    rank: int, rendezvous: str, chunk_size: int, empty_rank: bool, omit_metric: bool,
) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        torch.manual_seed(7)
        model = torch.nn.Linear(2, 2)
        reference = torch.nn.Linear(2, 2)
        reference.load_state_dict(model.state_dict())
        model = DistributedDataParallel(model)
        inputs = torch.arange(16, dtype=torch.float32).reshape(8, 2) / 10
        targets = inputs.flip(0)
        valid = torch.tensor([True, False, False, False, True, True, True, False])
        if empty_rank:
            valid[:4] = False
        expected = (reference(inputs)[valid] - targets[valid]).square().mean()
        expected.backward()
        shape = (4, 2) if chunk_size == 1 else (1, chunk_size, 2)
        local = slice(rank * 4, (rank + 1) * 4)
        loss = AuxLoss(
            [AuxLossConfig("pred", "target", loss_type="mse")],
            name="aux",
            mask_key="valid",
            dist_ctx=DistributedContext(device="cpu", global_rank=rank, world_size=2),
        )
        actual, _ = loss.compute(
            pred=model(inputs[local]).reshape(shape),
            target=targets[local].reshape(shape),
            valid=valid[local].reshape(shape[:-1]),
        )
        actual.backward()
        for observed, wanted in zip(model.module.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(observed.grad, wanted.grad)
        metrics = MetricAccumulator()
        if omit_metric:
            if rank == 1:
                metrics.add({"aux_loss": actual})
            with pytest.raises(ValueError, match="aux_loss.*missing"):
                metrics.mean(dist_ctx=loss.dist, distributed_keys=("aux_loss",))
            assert MetricAccumulator().mean(
                dist_ctx=loss.dist, distributed_keys=("aux_loss",)
            ) == {}
            return
        local_metric = 20000003.000000004 + rank
        metrics.add({"aux_loss": actual, "local_metric": torch.tensor(local_metric, dtype=torch.float64)})
        reported = metrics.mean(dist_ctx=loss.dist, distributed_keys=("aux_loss",))
        assert reported["aux_loss"] == pytest.approx(expected.item())
        assert reported["local_metric"] == local_metric
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("empty_rank", [False, True])
def test_distributed_auxiliary_mean_matches_pooled_predictions(
    tmp_path: Path, chunk_size: int, empty_rank: bool
) -> None:
    mp.spawn(
        _check_distributed_aux,
        args=(f"file://{tmp_path / 'rendezvous'}", chunk_size, empty_rank, False),
        nprocs=2,
        join=True,
    )


def test_distributed_reporting_rejects_missing_metrics_on_every_rank(tmp_path: Path) -> None:
    mp.spawn(
        _check_distributed_aux,
        args=(f"file://{tmp_path / 'rendezvous'}", 1, False, True),
        nprocs=2,
        join=True,
    )
