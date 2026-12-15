"""Host-owned checkpoint state round-trips beside learner state."""

from pathlib import Path

import pytest
import torch

from dex_rl.utils.checkpoint import (
    EXTRA_STATE_KEY,
    TRAIN_LOOP_STATE_KEY,
    CheckpointManager,
    build_checkpoint_state,
    restore_checkpoint_state,
)


class _Algo:
    device = "cpu"

    def __init__(self, value: int = 1) -> None:
        self.value = value
        self.restored_payload = None

    def checkpoint_state(self) -> dict:
        return {"learner": {"value": self.value}}

    def apply_startup_modifications(self) -> None:
        pass

    def restore_checkpoint(self, state: dict) -> None:
        self.restored_payload = state
        self.value = state["learner"]["value"]


def test_public_checkpoint_builder_namespaces_host_state() -> None:
    algo = _Algo(value=7)
    state = build_checkpoint_state(
        algo,
        update=13,
        extra_state={"environment": {"adr_level": 4}},
    )

    assert state == {
        "learner": {"value": 7},
        "update": 13,
        EXTRA_STATE_KEY: {"environment": {"adr_level": 4}},
    }


@pytest.mark.parametrize("key", [EXTRA_STATE_KEY, TRAIN_LOOP_STATE_KEY])
def test_host_owned_keys_are_refused_in_algorithm_state(key: str) -> None:
    """Both top-level host keys are written beside the algorithm's state and popped before the
    restore, so an algorithm that used either would lose it silently; the builder refuses it."""

    class _Clashing(_Algo):
        def checkpoint_state(self) -> dict:
            return {"learner": {"value": self.value}, key: {"mine": 1}}

    with pytest.raises(KeyError, match=f"{key!r} is reserved"):
        build_checkpoint_state(_Clashing(), update=1)


def test_checkpoint_manager_roundtrips_extra_state(tmp_path: Path) -> None:
    restored = []
    manager = CheckpointManager(
        str(tmp_path),
        "pbt",
        save_interval=1,
        extra_state_provider=lambda: {
            "environment": {"adr_level": 9},
            "observer": {"objective_window": [0.2, 0.7]},
        },
    )
    algo = _Algo(value=11)

    manager.step(0, 0.0, algo)
    checkpoint = next(tmp_path.glob("last_*.pth"))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload[EXTRA_STATE_KEY]["environment"]["adr_level"] == 9

    algo.value = -1
    assert manager.load(str(checkpoint), algo, extra_state_restorer=restored.append) == 1
    assert algo.value == 11
    assert EXTRA_STATE_KEY not in algo.restored_payload
    assert restored == [
        {
            "environment": {"adr_level": 9},
            "observer": {"objective_window": [0.2, 0.7]},
        }
    ]


@pytest.mark.parametrize("bound", [False, True])
def test_legacy_load_restores_learner_without_host_hooks(tmp_path: Path, bound: bool) -> None:
    checkpoint = tmp_path / "legacy.pth"
    torch.save(build_checkpoint_state(_Algo(value=17), update=6), checkpoint)
    algo = _Algo(value=-1)
    manager = CheckpointManager(str(tmp_path), "resume", save_interval=1)
    load = manager.load if bound else CheckpointManager.load

    assert load(str(checkpoint), algo) == 6
    assert algo.value == 17


def test_registered_restorer_sees_missing_extra_state() -> None:
    algo = _Algo(value=-1)
    restored = []
    update = restore_checkpoint_state(
        {"learner": {"value": 5}, "update": 3},
        algo,
        extra_state_restorer=restored.append,
    )

    assert update == 3
    assert algo.value == 5
    assert restored == [None]
