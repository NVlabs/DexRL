"""The runnable neural_blocks example runs to the end and shows what it claims."""

import os
import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "neural_blocks" / "basic_usage.py"


def test_basic_usage_example_runs():
    # Its own interpreter: the example registers blocks, which would stay in this session's
    # registry. Capped at the suite's four threads: conftest.py's set_num_threads does not reach it,
    # and an inherited MKL_NUM_THREADS would override OMP_NUM_THREADS alone.
    result = subprocess.run(
        [sys.executable, str(EXAMPLE)],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
    )
    assert result.returncode == 0, result.stderr
    for claim in (
        "All five build the same model: True",
        "Training reduced the loss: True",
        "predict() wrote: ['action', 'emb']",
        "validate() caught a miswired key",
        "Weights shared: True",
        "reset_state(dones): zeroed envs [0, 2]",
    ):
        assert claim in result.stdout, f"{claim!r} missing from:\n{result.stdout}"
