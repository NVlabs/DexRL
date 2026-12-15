"""Keep removed release components absent and recorded disabled settings readable."""

import ast
import re
import sys
import textwrap
from importlib import import_module
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from inspect import getsource
from pathlib import Path
from types import ModuleType

import pytest
import torch

from dex_rl.algos.dagger import DAgger
from dex_rl.algos.exploration import build_exploration_module
from dex_rl.algos.ppo import PPO
from dex_rl.algos.ppo.config import CriticConfig
from dex_rl.buffers import SlotBuffer
from dex_rl.nn.blocks.action_heads.gaussian import GaussianActionHeadBlock, GaussianActionHeadConfig
from dex_rl.utils.normalization import parse_normalization_cfg
from neural_blocks.registry import BLOCKS
from tests.fixtures import make_policy, make_ppo, make_rnd_cfg

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("release_prune_removed.txt")


def _entries() -> list[tuple[str, str]]:
    entries = []
    for line in MANIFEST.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        kind, target = line.split()
        if kind not in {"path", "symbol", "block"}:
            raise ValueError(f"Unknown removal kind: {kind}")
        entries.append((kind, target))
    if not entries or len(entries) != len(set(entries)):
        raise ValueError("Removal manifest must be nonempty and contain no duplicates")
    return entries


def _surviving_references(owner: type | ModuleType, name: str) -> list[int]:
    """Line numbers in ``owner``'s source that assign ``name`` or read it unresolvably.

    An assignment through ``self`` / ``cls`` always counts. A read or ``del`` through
    ``self`` / ``cls`` -- or, in a module owner, any bare-name load -- counts only when
    ``hasattr(owner, name)`` is false: a removed override may still read the base
    implementation it inherits.

    Matching is by name, not by binding: in a module owner a function-local variable,
    parameter or comprehension target spelled like a removed symbol is flagged, and a module
    that imports or defines the name again passes here (the ``vars`` check on the same owner
    catches both). A bare-name ``del`` and ``setattr`` / ``__dict__`` writes are not examined.
    """
    resolvable = hasattr(owner, name)
    lines = []
    for node in ast.walk(ast.parse(textwrap.dedent(getsource(owner)))):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in {"self", "cls"}
            and node.attr == name
        ):
            if isinstance(node.ctx, ast.Store) or not resolvable:
                lines.append(node.lineno)
        elif (
            isinstance(owner, ModuleType)
            and isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, ast.Load)
            and not resolvable
        ):
            lines.append(node.lineno)
    return lines


@pytest.mark.parametrize(("kind", "target"), _entries())
def test_removed_component_stays_absent(kind: str, target: str) -> None:
    if kind == "path":
        assert not (ROOT / target).exists(), f"Removed path reappeared: {target}"
        if target.startswith("src/") and target.endswith(".py"):
            module = target.removeprefix("src/").removesuffix(".py").replace("/", ".")
            assert find_spec(module) is None, f"Removed module is importable: {module}"
    elif kind == "symbol":
        module, qualified = target.split(":")
        owner = import_module(module)
        parts = qualified.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part)
        # A removed override may still inherit the retained base implementation.
        assert parts[-1] not in vars(owner), f"Removed symbol reappeared: {target}"
        assert parts[-1] not in vars(owner).get("__annotations__", {}), (
            f"Removed symbol annotation reappeared: {target}"
        )
        assert not _surviving_references(owner, parts[-1]), (
            f"Removed symbol still assigned or referenced: {target}"
        )
    elif kind == "block":
        assert target not in BLOCKS, f"Removed block is registered: {target}"
    else:
        raise AssertionError(f"Unknown removal kind: {kind}")


HALF_REMOVED_SOURCE = """
class RetainedBase:
    def retained(self):
        return 1


class HalfRemoved(RetainedBase):
    def run(self):
        return self.removed_call() + self.retained()

    @classmethod
    def build(cls):
        return cls.removed_factory()


class Reassigned(RetainedBase):
    def __init__(self):
        self.retained = 2
        self.removed_state = 0


def run():
    return removed_helper()


def kept():
    return run()
"""


def test_surviving_reference_check_catches_half_removed_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "half_removed.py"
    path.write_text(HALF_REMOVED_SOURCE)
    spec = spec_from_file_location("half_removed", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # getsource finds a class by its module
    spec.loader.exec_module(module)

    assert _surviving_references(module.HalfRemoved, "removed_call")
    assert _surviving_references(module.HalfRemoved, "removed_factory"), "a read through cls"
    assert not _surviving_references(module.HalfRemoved, "retained"), "an inherited read is allowed"
    assert _surviving_references(module.Reassigned, "retained"), "an assignment always counts"
    assert _surviving_references(module.Reassigned, "removed_state")
    assert _surviving_references(module, "removed_helper")
    assert not _surviving_references(module, "run"), "a read of a name the module defines"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("losses", {"value": {"weight": 1.0}}),
        ("task_weighted", True),
        ("successor_monitor", {"envs": 1}),
        ("normalize_skip_last", 1),
    ],
)
def test_removed_critic_settings_are_refused(
    key: str, value: dict[str, dict[str, float]] | dict[str, int] | bool | int
) -> None:
    with pytest.raises(ValueError, match=rf"critic\.{re.escape(key)}.*not in this release"):
        CriticConfig.from_dict({"optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}, key: value})


def test_recorded_critic_settings_stay_readable() -> None:
    cfg = CriticConfig.from_dict(
        {
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "losses": None,
            "task_weighted": False,
            "successor_monitor": None,
            "normalize_skip_last": 0,
        }
    )
    assert cfg.losses is None
    assert cfg.task_weighted is False
    assert cfg.successor_monitor is None
    assert cfg.normalize_skip_last == 0


@pytest.mark.parametrize("algorithm", [PPO, DAgger])
def test_task_configuration_is_refused_at_algorithm_construction(
    algorithm: type[PPO] | type[DAgger],
) -> None:
    policy = make_policy(3, 2)
    buffer = SlotBuffer(horizon=4, slots_per_round=1, device="cpu")
    cfg = {
        "obs_shape": (3,),
        "action_shape": (2,),
        "num_envs": 1,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
        "task": {"index_key": "obs", "num_tasks": 3},
    }
    with pytest.raises(ValueError, match=r"algo_cfg\.task.*not in this release"):
        algorithm(policy, buffer, cfg, num_updates=1)


def test_task_checkpoint_is_refused_before_restore() -> None:
    algo, policy, _ = make_ppo(3, 2)
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    state = algo.checkpoint_state()
    state["policy"] = {
        k: v + 1.0 if v.is_floating_point() else v for k, v in state["policy"].items()
    }
    state["task"] = {"num_tasks": 3, "weights": torch.ones(3), "weight_mode": "uniform"}
    with pytest.raises(ValueError, match=r"checkpoint task.*not in this release"):
        algo.restore_checkpoint(state)
    after = policy.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_removed_per_task_reward_normalization_is_refused() -> None:
    cfg = make_rnd_cfg(3)
    cfg["reward_normalization"]["per_task"] = {"key": "obs", "kind": "index", "num_tasks": 3}
    algo_cfg = {
        "obs_shape": (3,),
        "action_shape": (2,),
        "critic_obs_shape": None,
        "obs_keys_shapes": {"obs": (3,)},
        "num_envs": 2,
    }
    with pytest.raises(ValueError, match=r"reward_normalization\.per_task.*not in this release"):
        build_exploration_module(cfg, algo_cfg=algo_cfg, num_envs=2, gamma=0.99, device="cpu")


def test_removed_advantage_group_is_refused() -> None:
    cfg = {
        "normalization": {
            "advantage": {
                "enabled": True,
                "scope": "rollout",
                "cross_rank": False,
                "group_by": "task",
            }
        }
    }
    with pytest.raises(ValueError, match=r"advantage\.group_by.*not in this release"):
        parse_normalization_cfg(cfg)


def test_removed_sigma_rows_are_refused() -> None:
    cfg = GaussianActionHeadConfig(
        input_dim=4,
        action_dim=2,
        log_std_init=0.0,
        mean_activation="none",
        sigma_mode="free",
        log_std_bounds=[float("-inf"), float("inf")],
        sampling_mode="icdf",
        num_sigma_blocks=2,
        inputs={"emb": "emb", "action": "action"},
        outputs={"loc": "loc", "scale": "scale", "log_prob": "log_prob", "entropy": "entropy"},
    )
    with pytest.raises(ValueError, match=r"num_sigma_blocks.*not in this release"):
        GaussianActionHeadBlock(cfg)
