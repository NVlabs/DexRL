"""The wandb run lookup at checkpoint resolution is retried with backoff.

Observed failure: 48 ranks called ``wandb.Api().run``
at once, three per-process services answered "busy", the ranks raised and
the gang collapsed at boot. The service is busy, not broken: a retry fixes it.
"""
import logging
import time

import pytest

from dex_rl.utils import checkpoint as ck


class _FlakyApi:
    def __init__(self, fail_times: int):
        self.fail_times = fail_times
        self.calls = 0

    def run(self, path):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise Exception("service process is busy and did not respond in time")
        return ("run", path)


def test_lookup_retries_then_succeeds():
    api = _FlakyApi(fail_times=3)
    slept = []
    out = ck._api_run_with_retry(api, "e/p/r", attempts=5, base_delay_s=1.0, sleep=slept.append)
    assert out == ("run", "e/p/r")
    assert api.calls == 4
    assert len(slept) == 3
    # exponential: each wait is at least double the base of the previous one
    assert slept[0] >= 1.0 and slept[1] >= 2.0 and slept[2] >= 4.0


def test_lookup_gives_up_after_attempts_and_reraises():
    api = _FlakyApi(fail_times=99)
    slept = []
    with pytest.raises(Exception, match="busy"):
        ck._api_run_with_retry(api, "e/p/r", attempts=3, base_delay_s=0.5, sleep=slept.append)
    assert api.calls == 3
    assert len(slept) == 2          # no sleep after the final failure


def test_first_try_success_does_not_sleep():
    api = _FlakyApi(fail_times=0)
    slept = []
    assert ck._api_run_with_retry(api, "e/p/r", sleep=slept.append) == ("run", "e/p/r")
    assert api.calls == 1 and slept == []


def test_any_zero_arg_call_is_retried_with_the_same_backoff_and_named_in_the_warning(caplog):
    """The run lookup's retry is the general ``retry_wandb_api_call``: any zero-arg call (a viewer
    read, a file listing, a download) gets the same bounded attempts and doubling backoff, the
    warning names the call, and the last failure is raised unchanged once the attempts are spent."""
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise Exception("service process is busy and did not respond in time")
        return "viewer"

    slept = []
    with caplog.at_level(logging.WARNING, logger="dex_rl.utils.checkpoint"):
        out = ck.retry_wandb_api_call(flaky, what="W&B viewer lookup", attempts=4, base_delay_s=1.0,
                                      sleep=slept.append)
    assert out == "viewer" and len(calls) == 3
    assert len(slept) == 2 and slept[0] >= 1.0 and slept[1] >= 2.0
    assert len(caplog.records) == 2 and all("W&B viewer lookup failed" in r.getMessage() for r in caplog.records)
    with pytest.raises(ValueError, match="401"):
        ck.retry_wandb_api_call(lambda: (_ for _ in ()).throw(ValueError("HTTP 401")), what="client",
                                attempts=2, base_delay_s=0.5, sleep=slept.append)
    assert len(slept) == 3


def test_the_retry_sleeps_through_time_sleep_unless_a_caller_injects_its_own(monkeypatch):
    """Without an injected ``sleep`` the backoff goes through ``time.sleep`` as it stands at call
    time, which is what lets a caller several frames up (own-run recovery) spy on it."""
    slept = []
    monkeypatch.setattr(time, "sleep", slept.append)
    attempts = []

    def once_busy():
        attempts.append(1)
        if len(attempts) == 1:
            raise Exception("service process is busy and did not respond in time")
        return "ok"

    assert ck.retry_wandb_api_call(once_busy, what="run lookup", base_delay_s=1.0) == "ok"
    assert len(slept) == 1 and 1.0 <= slept[0] <= 1.25


class _BusyOnce:
    """A W&B public-API object whose named methods answer "busy" on their first call."""

    def __init__(self, **answers):
        self.answers = answers
        self.calls = {name: 0 for name in answers}

    def __getattr__(self, name):
        if name not in self.__dict__.get("answers", {}):
            raise AttributeError(name)

        def method(*args, **kwargs):
            self.calls[name] += 1
            if self.calls[name] == 1:
                raise Exception("service process is busy and did not respond in time")
            answer = self.answers[name]
            return answer(*args, **kwargs) if callable(answer) else answer
        return method


def test_the_teacher_config_fetch_lists_the_run_files_under_the_retry(monkeypatch):
    """``load_run_config`` on a ``wandb:`` reference builds the client and lists the run's files
    through the bounded retry: one busy answer from each costs one backoff, not the DAgger
    rollout worker that fetches its teacher config at boot."""
    import sys
    import types

    run = _BusyOnce(files=lambda names: [])
    constructions = []

    class Api:
        def __init__(self, timeout):
            constructions.append(timeout)
            if len(constructions) == 1:
                raise Exception("service process is busy and did not respond in time")

        def run(self, path):
            assert path == "e/p/r"
            return run

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(Api=Api))
    slept = []
    monkeypatch.setattr(ck.time, "sleep", slept.append)
    assert ck.load_run_config("wandb:e/p/r") == {}
    assert constructions == [120, 120]
    assert run.calls["files"] == 2
    assert len(slept) == 2


def test_the_resume_resolve_lists_files_and_artifacts_under_the_retry(tmp_path, monkeypatch):
    """``_resolve_run_under_lock`` (the ``--resume`` / ``wandb:`` resolve every node runs at
    boot) drains the run's file listing and its artifact listing inside the retry, so a busy
    answer to either costs one backoff instead of the rank."""
    run = _BusyOnce(files=lambda: [], logged_artifacts=lambda: iter(()))
    slept = []
    monkeypatch.setattr(ck.time, "sleep", slept.append)
    with pytest.raises(FileNotFoundError, match="No checkpoints found in run r1"):
        ck._resolve_run_under_lock(run=run, run_id="r1", nn_dir=str(tmp_path / "nn"),
                                   cfg_dir=str(tmp_path / "configs"), prefer="latest")
    assert run.calls == {"files": 2, "logged_artifacts": 2}
    assert len(slept) == 2


CALL_ROUND_TRIPS = {"Api", "project", "run", "runs", "file", "files", "artifact", "logged_artifacts"}
"""Public-API calls that reach the W&B service: the client, a project / run / file / artifact
lookup or listing. Byte transfers (``download``) are outside the retry by design."""
PROPERTY_ROUND_TRIPS = {"viewer", "default_entity", "summary"}
"""Public-API attribute reads that can reach the service: ``Api.viewer`` asks the service who
the key belongs to, ``Api.default_entity`` runs its own cached service query, and a lazily
constructed ``Run``'s ``summary`` loads the run's full data on first read. Attributes of an
object already fetched (``run.id``, ``run.state``, ``file.name``, ``artifact.aliases``) are
local metadata and are not round trips."""


def wandb_round_trip_sites(source: str, where: str) -> tuple[list[str], list[str]]:
    """Every W&B public-API round trip in ``source`` and the ones outside ``retry_wandb_api_call``.

    A round trip is a call whose attribute callee is in :data:`CALL_ROUND_TRIPS`, or a property
    read whose attribute is in :data:`PROPERTY_ROUND_TRIPS` (an ``ast.Attribute`` that is not
    itself being called). Each site is under the retry when some enclosing node is a
    ``retry_wandb_api_call(...)`` call, which is where the lambda it runs sits."""
    import ast

    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    called = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)}

    def under_retry(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "retry_wandb_api_call":
                return True
        return False

    sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in CALL_ROUND_TRIPS:
            sites.append(node)
        elif isinstance(node, ast.Attribute) and node.attr in PROPERTY_ROUND_TRIPS and node not in called:
            sites.append(node)
    seen, bare = [], []
    for site in sorted(sites, key=lambda node: (node.lineno, node.col_offset)):
        text = f"{where}:{site.lineno} {ast.unparse(site)}"
        seen.append(text)
        if not under_retry(site):
            bare.append(text)
    return seen, bare


def test_every_wandb_public_api_round_trip_in_the_checkpoint_modules_sits_under_the_retry():
    """The contract the retry helper's docstring states, pinned: in ``checkpoint.py`` and
    ``recovery.py`` every call that constructs the client or looks up or lists a project, run,
    file or artifact, and every property read that reaches the service (the viewer), is made
    inside a ``retry_wandb_api_call`` lambda. Byte transfers (``download``) are outside it by
    design and are not in the sets."""
    import inspect

    from dex_rl.utils import recovery

    seen, bare = [], []
    for module in (ck, recovery):
        module_seen, module_bare = wandb_round_trip_sites(inspect.getsource(module), module.__name__)
        seen += module_seen
        bare += module_bare
    assert len(seen) >= 12, seen
    assert any("api.viewer" in site for site in seen), seen
    assert bare == [], bare


def test_the_round_trip_gate_sees_property_reads_as_well_as_calls():
    """The gate itself, on a snippet: a bare ``api.viewer`` read is a bare round trip, the same
    read inside the retry lambda is a covered one, a call is covered or bare the same way, and a
    local attribute of a fetched object is no round trip at all."""
    source = (
        "viewer = api.viewer\n"
        "entity = api.default_entity\n"
        "ok = retry_wandb_api_call(lambda: api.viewer, what='viewer')\n"
        "runs = retry_wandb_api_call(lambda: list(api.runs('e/p')), what='runs')\n"
        "files = run.files()\n"
        "name = runs[0].id\n"
    )
    seen, bare = wandb_round_trip_sites(source, "snippet")
    assert seen == [
        "snippet:1 api.viewer",
        "snippet:2 api.default_entity",
        "snippet:3 api.viewer",
        "snippet:4 api.runs('e/p')",
        "snippet:5 run.files()",
    ]
    assert bare == ["snippet:1 api.viewer", "snippet:2 api.default_entity", "snippet:5 run.files()"]
