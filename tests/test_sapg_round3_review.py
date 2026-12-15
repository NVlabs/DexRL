"""Default PPO costs and legacy SAPG coefficient identity remain explicit contracts."""

import copy
from collections.abc import Callable

import pytest
import torch
from sapg_fixtures import sapg_cfg

from dex_rl.core.planner import Plan
from dex_rl.utils.running_norm import RunningNorm
from scripts._migration.convert_sapg_checkpoint import convert_config, convert_state
from tests.test_obs_stats_update import fill_rollout, make_algo


def test_unsynchronized_normalizer_only_checks_batch_moments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checks = []
    isfinite = torch.isfinite

    def record(value: torch.Tensor) -> torch.Tensor:
        checks.append(value)
        return isfinite(value)

    normalizer = RunningNorm((3,))
    monkeypatch.setattr(torch, "isfinite", record)
    normalizer.update(torch.arange(24).reshape(8, 3).float())
    assert len(checks) == 2
    assert normalizer.count.item() == 8


@pytest.mark.parametrize("seq_length", [1, 2])
def test_actor_and_critic_share_one_metadata_extraction_per_update(
    monkeypatch: pytest.MonkeyPatch, seq_length: int
) -> None:
    import dex_rl.core.algorithm as algorithm_module
    import dex_rl.models.critics.critic as critic_module

    extracted = []
    extract = algorithm_module.extract_planner_metadata

    def record(view: dict[str, torch.Tensor], total: int) -> dict[str, torch.Tensor]:
        metadata = extract(view, total)
        extracted.append(metadata)
        return metadata

    monkeypatch.setattr(algorithm_module, "extract_planner_metadata", record)
    monkeypatch.setattr(critic_module, "extract_planner_metadata", record, raising=False)
    algo = make_algo("first_epoch", "first_epoch")
    algo.seq_length = seq_length
    planned = []
    for planner in (algo.planner, algo.critic.planner):
        plan = planner.plan

        def record_plan(
            total: int,
            chunk: int,
            num_epochs: int,
            *,
            device: torch.device,
            can_slice: bool,
            meta: dict[str, torch.Tensor],
            _plan: Callable[..., Plan] = plan,
        ) -> Plan:
            planned.append(meta)
            return _plan(total, chunk, num_epochs, device=device, can_slice=can_slice, meta=meta)

        monkeypatch.setattr(planner, "plan", record_plan)
    try:
        for update in range(2):
            fill_rollout(algo)
            algo.update()
            assert len(extracted) == update + 1
            assert len(planned) == 2 * (update + 1)
            assert planned[-1] is planned[-2] is extracted[-1]
        assert extracted[0] is not extracted[1]
    finally:
        algo.close()


@pytest.mark.parametrize(
    "ids", [[0.0, 50.0], [50.0, 25.0], [50.0, float("nan")], [[50.0, 0.0]], []]
)
def test_legacy_state_rejects_noncanonical_coefficient_order(
    ids: list[float] | list[list[float]],
) -> None:
    state = {"blocks.embedding.table.coefficient_ids": torch.tensor(ids)}
    with pytest.raises(ValueError, match="coefficient.*order"):
        convert_state(state)


@pytest.mark.parametrize("section", ["policy", "critic"])
def test_legacy_config_rejects_noncanonical_coefficient_order(section: str) -> None:
    config = sapg_cfg()
    block = next(
        b
        for b in config[section]["graph"].values()
        if b.get("type") == "SapgCoefficientEmbeddingBlock"
    )
    block.pop("num_blocks")
    block["coefficient_ids"] = [0.0, 50.0]
    before = copy.deepcopy(config)
    with pytest.raises(ValueError, match="coefficient.*order"):
        convert_config(config)
    assert block["coefficient_ids"] == [0.0, 50.0]
    assert config == before


@pytest.mark.parametrize("count", [4, 32])
def test_canonical_legacy_config_preserves_table_row_identity(count: int) -> None:
    config = sapg_cfg()
    for section in ("policy", "critic"):
        for block in config[section]["graph"].values():
            if block.get("type") in ("SapgCoefficientEmbeddingBlock", "SapgCoefficientLogStdBlock"):
                block.pop("num_blocks")
                block["coefficient_ids"] = torch.linspace(50, 0, count).tolist()
    before = copy.deepcopy(config)
    converted = convert_config(config)
    assert config == before
    for section in ("policy", "critic"):
        for block in converted[section]["graph"].values():
            if block.get("type") in ("SapgCoefficientEmbeddingBlock", "SapgCoefficientLogStdBlock"):
                assert block["num_blocks"] == count
                assert "coefficient_ids" not in block
