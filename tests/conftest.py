"""Pytest configuration for dex-rl tests.

Integration tests in ``test_*_integration.py`` start Isaac Sim during
module import, which hangs under default pytest collection. They are
written to be run as standalone scripts via the Isaac Lab conda env:

    conda run -n env_isaaclab python tests/test_dagger_task_integration.py --task <DAgger task id> ...

Performance sweeps under ``tests/bench/test_*.py`` are not collected
either — they're meant to be invoked directly as scripts on a CUDA
box and have no pass/fail criterion. The correctness gate at
``tests/bench/test_gae_correctness.py`` is still collected because
it matches the default ``test_*.py`` discovery pattern under a
non-ignored prefix here (``bench/`` is a subdirectory, and we only
ignore the perf sweep filename explicitly).
"""
import os
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path

import pytest

# pytest.ini puts this checkout's src/ first for pytest itself; child interpreters
# (subprocess probes) inherit only the environment, so it goes first there too,
# or a worktree's probe would import whatever dex_rl the venv installs.
_SRC = str(Path(__file__).resolve().parents[1] / "src")
os.environ["PYTHONPATH"] = os.pathsep.join(
    [_SRC, *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))]
)

# Most of these tests run tiny tensors — a batch of 32 windows through a 16-unit
# LSTM — where torch's default intra-op pool (one thread per core) spends more
# time on synchronization barriers than on arithmetic: the recurrent learning
# tests take 568s at this host's 24 threads against 8.5s at one. Four is the
# measured optimum for the suite as a whole (61.8s, against 77.3s at one thread),
# since a handful of CNN tests do want real parallelism, and it is also what CI
# grants the job. Pinning it matters most there: torch sizes the pool from the
# host's core count, which on a shared runner node has nothing to do with the
# four CPUs the cgroup actually allows. The suite also shares its host with other
# concurrent suites, so OpenMP and the BLAS libraries get the same cap, set before
# NumPy or Torch is first imported so spawned workers inherit it. Variables the
# environment already sets (CI's) are kept; DEX_TEST_THREADS raises the cap.
_TEST_THREADS = int(os.environ.get("DEX_TEST_THREADS", "4"))
if _TEST_THREADS < 1:
    raise ValueError(f"DEX_TEST_THREADS must be a positive thread count, got {_TEST_THREADS}")
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_name, str(_TEST_THREADS))

import torch  # noqa: E402 -- after the cap: the BLAS libraries read it when they load

torch.set_num_threads(_TEST_THREADS)
torch.set_num_interop_threads(_TEST_THREADS)

def pytest_configure(config):
    # The fast set for the replay-buffer work (SlotBuffer + slot table, the
    # plugin families and their declarations, the composition check, the
    # sampling strategies, the planner, the legacy-oracle byte-identity pins):
    #     python -m pytest -m replay_buffer -q -p no:cacheprovider
    # Registered here so --strict-markers accepts it; the same marker name is
    # used in dex_scale so the two commands read identically.
    config.addinivalue_line(
        "markers", "replay_buffer: fast CPU-only tests covering the slot buffer, its plugins "
                   "and the minibatch planner (run with -m replay_buffer)")
    # omegaconf >= 2.4 (the Isaac Lab 3 venv) deprecates register_new_resolver in
    # favour of register_resolver, which the omegaconf in the production image
    # does not have; src/dex_rl/__init__.py keeps the portable call, so the
    # deprecation is third-party noise here, not a defect.
    config.addinivalue_line(
        "filterwarnings",
        r"ignore:register_new_resolver\(\) is deprecated:UserWarning")


@pytest.fixture
def isolate_algorithm_registry() -> Iterator[None]:
    """Restore registry contents without replacing the process-global mapping."""
    from dex_rl.algos import ALGORITHMS

    entries = deepcopy(ALGORITHMS)
    try:
        yield
    finally:
        ALGORITHMS.clear()
        ALGORITHMS.update(entries)


collect_ignore_glob = [
    "test_*_integration.py",
    "bench/test_gae_perf.py",
    "bench/test_lstm_encoder_perf.py",
]
