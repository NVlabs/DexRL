from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from dex_rl.algos.registry import assemble_algorithm
from dex_rl.config import TrainingRunConfig
from dex_rl.utils import checkpoint
from dex_rl.utils.distributed import DistributedContext
from tests.test_critic_initialization import assert_equal, make_algo, parent_checkpoint


@pytest.mark.parametrize(
    "components",
    [("policy",), ("critic",), ("policy", "critic"), ("policy", "critic", "value_normalizer")],
)
def test_named_warm_start_restores_only_selected_components(
    tmp_path: Path, components: tuple[str, ...]
) -> None:
    source, path = parent_checkpoint(tmp_path)
    target, _ = make_algo(seed=9)
    fresh, _ = make_algo(seed=9)
    rng = torch.get_rng_state().clone()
    with patch("torch.load", wraps=torch.load) as load:
        checkpoint.warm_start_from_checkpoint(
            target, str(path), DistributedContext(device="cpu"), components=components
        )
    assert load.call_count == 1
    expected_policy = source if "policy" in components else fresh
    assert_equal(
        checkpoint.policy_weight_scope(target.policy, target.policy.state_dict()),
        checkpoint.policy_weight_scope(target.policy, expected_policy.policy.state_dict()),
    )
    expected_critic = source if "critic" in components else fresh
    assert_equal(target.critic.graph.state_dict(), expected_critic.critic.graph.state_dict())
    expected_value = source if "value_normalizer" in components else fresh
    assert_equal(target.value_normalizer.state_dict(), expected_value.value_normalizer.state_dict())
    assert not target.optimizer.state and not target.critic.optimizer.state
    assert target.checkpoint_state()["update_count"] == 0
    assert torch.equal(torch.get_rng_state(), rng)
    source.close()
    target.close()
    fresh.close()


@pytest.mark.parametrize("components", [(), ("optimizer",), ("policy", "policy")])
def test_warm_start_rejects_invalid_selection_before_reading(components: tuple[str, ...]) -> None:
    target, _ = make_algo()
    with patch("torch.load") as load:
        with pytest.raises(ValueError, match="components"):
            checkpoint.warm_start_from_checkpoint(
                target, "missing.pth", DistributedContext(device="cpu"), components=components
            )
    load.assert_not_called()
    target.close()


def test_requested_critic_must_exist_before_policy_is_modified(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    state = source.checkpoint_state()
    del state["priv_critic"]
    torch.save(state, path)
    target, _ = make_algo(seed=9)
    before = {key: value.clone() for key, value in target.policy.state_dict().items()}
    with pytest.raises(ValueError, match="critic.*priv_critic"):
        checkpoint.warm_start_from_checkpoint(
            target, str(path), DistributedContext(device="cpu"), components=("policy", "critic")
        )
    assert_equal(before, target.policy.state_dict())
    source.close()
    target.close()


def test_run_config_selects_components_without_legacy_critic_flag(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    fresh, exp = make_algo(seed=9)
    exp.init_policy_ckpt = str(path)
    exp.init_components = ["policy", "critic"]
    target = assemble_algorithm("ppo", exp=exp, dist_ctx=DistributedContext(device="cpu"))
    assert_equal(target.critic.graph.state_dict(), source.critic.graph.state_dict())
    assert_equal(target.value_normalizer.state_dict(), fresh.value_normalizer.state_dict())
    source.close()
    fresh.close()
    target.close()


def test_explicit_components_require_a_source() -> None:
    fresh, exp = make_algo()
    exp.init_components = ["policy"]
    with pytest.raises(ValueError, match="init_components.*init_policy_ckpt"):
        assemble_algorithm("ppo", exp=exp, dist_ctx=DistributedContext(device="cpu"))
    fresh.close()


def test_explicit_components_cannot_conflict_with_legacy_critic_opt_in(tmp_path: Path) -> None:
    source, path = parent_checkpoint(tmp_path)
    fresh, exp = make_algo()
    exp.init_policy_ckpt = str(path)
    exp.init_components = ["policy"]
    assert exp.critic is not None
    exp.critic["init_from_policy"] = True
    with pytest.raises(ValueError, match="init_components.*init_from_policy"):
        assemble_algorithm("ppo", exp=exp, dist_ctx=DistributedContext(device="cpu"))
    source.close()
    fresh.close()


def test_component_selection_survives_native_config_parsing() -> None:
    exp = TrainingRunConfig.from_dex_rl_cfg(
        {"init_components": ["policy", "critic"]},
        task_id="warm-start-config",
        algorithm="ppo",
        init_policy_ckpt="parent.pth",
        num_envs=4,
        device="cpu",
    )
    assert exp.init_components == ["policy", "critic"]
