"""Teardown that preserves the error which triggered it.

Kit's ``SimulationApp.close`` exits the process with the status it is handed (0 by default),
so the error that triggered teardown never reaches the interpreter's traceback printer or the
exit status unless ``close_app_on_exit`` reports it first; those cases run this file as a child
process. ``close_on_exit`` closes any other resource through its plain ``close()``.
"""

import os
import subprocess
import sys

import pytest

from dex_rl.utils.cleanup import close_app_on_exit, close_on_exit


class _FastShutdownApp:
    """Ends the process from ``close`` with the status it is handed."""

    def close(self, *, exit_code: int = 0) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)


def _failing_body() -> None:
    with close_app_on_exit(_FastShutdownApp()):
        raise ValueError("the task failed to build")


def _succeeding_body() -> None:
    with close_app_on_exit(_FastShutdownApp()):
        print("trained")


def _run_child(body: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, __file__, body],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_failing_body_prints_its_traceback_and_exits_nonzero():
    child = _run_child("_failing_body")
    assert child.returncode == 1, (child.returncode, child.stderr)
    assert "Traceback (most recent call last)" in child.stderr
    assert "ValueError: the task failed to build" in child.stderr


def test_succeeding_body_closes_with_status_zero():
    child = _run_child("_succeeding_body")
    assert child.returncode == 0, (child.returncode, child.stderr)
    assert child.stdout == "trained\n"
    assert "Traceback" not in child.stderr


class _ReturningApp:
    """An app whose close returns (no fast shutdown), recording the status it was handed."""

    exit_code: int | None = None

    def close(self, *, exit_code: int = 0) -> None:
        self.exit_code = exit_code


class _BrokenStream:
    def write(self, text: str) -> int:
        raise BrokenPipeError

    def flush(self) -> None:
        raise BrokenPipeError


def test_a_broken_stderr_still_closes_the_app(monkeypatch: pytest.MonkeyPatch):
    app = _ReturningApp()
    monkeypatch.setattr(sys, "stderr", _BrokenStream())
    with pytest.raises(BrokenPipeError) as raised, close_app_on_exit(app):
        raise ValueError("the task failed to build")
    assert app.exit_code == 1
    assert isinstance(raised.value.__context__, ValueError)


class _Environment:
    """A gym-style environment: ``close`` takes no arguments."""

    closed = False

    def close(self) -> None:
        self.closed = True


def test_a_failing_body_still_closes_a_plain_resource():
    env = _Environment()
    with pytest.raises(ValueError, match="rollout failed"), close_on_exit(env, name="environment"):
        raise ValueError("rollout failed")
    assert env.closed


if __name__ == "__main__":
    {"_failing_body": _failing_body, "_succeeding_body": _succeeding_body}[sys.argv[1]]()
