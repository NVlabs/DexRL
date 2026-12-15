"""The root conftest caps the thread pools a test process would otherwise size to the host.

Each test runs the conftest in a fresh process from an environment without the variables, so
the result does not depend on what the host or CI exports, and reads that process's Torch pools
right after the conftest ran, before anything else can resize them.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

CONFTEST = Path(__file__).with_name("conftest.py")
BLAS_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
# Runs the conftest, then prints the session's intra- and inter-op pools, the five variables and
# a fresh child's intra-op pool, which the child sizes from the variables it inherits.
SESSION = (
    "import os, runpy, subprocess, sys\n"
    "runpy.run_path(sys.argv[1])\n"
    "import torch\n"
    "print(torch.get_num_threads(), torch.get_num_interop_threads(), flush=True)\n"
    "print(*(os.environ[name] for name in sys.argv[2:]), flush=True)\n"
    "subprocess.run([sys.executable, '-c', 'import torch; print(torch.get_num_threads())'], check=True)\n"
)


def _capped_session(**env: str) -> list[list[str]]:
    base = {k: v for k, v in os.environ.items() if k not in (*BLAS_VARIABLES, "DEX_TEST_THREADS")}
    session = subprocess.run(
        [sys.executable, "-c", SESSION, str(CONFTEST), *BLAS_VARIABLES],
        env={**base, **env},
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.split() for line in session.stdout.splitlines()]


@pytest.mark.parametrize(("env", "cap"), [({}, "4"), ({"DEX_TEST_THREADS": "2"}, "2")])
def test_the_session_and_its_children_start_at_the_cap(env, cap):
    assert _capped_session(**env) == [[cap] * 2, [cap] * len(BLAS_VARIABLES), [cap]]


def test_variables_the_environment_sets_are_kept_and_torch_still_takes_the_cap():
    # CI exports OMP and MKL at 4: the variables keep that, so only the conftest's setters bring the
    # session's pools to DEX_TEST_THREADS. The child is not checked: it follows the kept variables.
    preset = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    torch_pools, variables, _ = _capped_session(**preset, DEX_TEST_THREADS="2")
    assert (torch_pools, variables) == (["2", "2"], ["4", "2", "4", "2", "2"])
