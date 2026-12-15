"""Tests for configurable "best checkpoint" selection.

Pins the BestCheckpointPolicy mechanism: a configurable, optionally
per-bucket reduction of the per-update metrics dict (e.g. one best per ADR
level scored on success), with the reward-based global best as the
back-compat default.
"""
import os
from pathlib import Path

import pytest

from dex_rl.utils.checkpoint import (
    BestCheckpointPolicy,
    CheckpointManager,
    _pick_pth,
    get_best_selector,
    register_best_selector,
    resolve_checkpoint,
)


class _StubAlgo:
    def checkpoint_state(self):
        return {"w": 1}


def _mgr(tmp_path, **kw):
    kw.setdefault("save_interval", 1)
    kw.setdefault("save_best_after", 0)
    kw.setdefault("save_best", True)
    return CheckpointManager(str(tmp_path), "t", **kw)


# ---------------------------------------------------------------------------
# Default behavior — reward-based global best (back-compat)
# ---------------------------------------------------------------------------

def test_default_policy_is_reward_global_best(tmp_path):
    ck = _mgr(tmp_path)
    algo = _StubAlgo()

    ck.step(0, {"Env/ep_rew_mean": 1.0}, algo)
    assert (tmp_path / "best_t.pth").exists()
    assert ck.best_reward == 1.0

    ck.step(1, {"Env/ep_rew_mean": 2.0}, algo)   # improves
    assert ck.best_reward == 2.0

    ck.step(2, {"Env/ep_rew_mean": 0.5}, algo)   # worse → no change
    assert ck.best_reward == 2.0


def test_reporting_handoff_preserves_scores_and_saves_on_the_new_host(tmp_path):
    import io

    import torch

    source = _mgr(tmp_path / "source")
    algo = _StubAlgo()
    source.step(1, {"Env/ep_rew_mean": 10.0}, algo)
    stream = io.BytesIO()
    torch.save(source.selection_state(), stream)
    stream.seek(0)
    target = _mgr(tmp_path / "target")
    target.restore_selection_state(torch.load(stream, weights_only=True))
    assert target.best_scores == source.best_scores
    assert target.save_final(1, algo).startswith(str(tmp_path / "target"))
    target.step(2, {"Env/ep_rew_mean": 8.0}, algo)
    assert target.best_reward == 10.0
    assert not (tmp_path / "target" / "best_t.pth").exists()
    target.step(3, {"Env/ep_rew_mean": 11.0}, algo)
    assert target.best_reward == 11.0
    assert (tmp_path / "target" / "best_t.pth").exists()


def test_reporting_handoff_keeps_independent_bucket_smoothing(tmp_path):
    policy = BestCheckpointPolicy.from_dict({"score": "score", "group_by": "level", "smoothing": 0.5})
    source = _mgr(tmp_path / "source", best_policy=policy)
    target = _mgr(tmp_path / "target", best_policy=policy)
    algo = _StubAlgo()
    source.step(1, {"score": 10.0, "level": 1.0}, algo)
    source.step(2, {"score": 20.0, "level": 2.0}, algo)
    target.restore_selection_state(source.selection_state())
    for update, score, level in ((3, 0.0, 1.0), (4, 12.0, 1.0), (5, 22.0, 2.0)):
        for manager in (source, target):
            manager.step(update, {"score": score, "level": level}, algo)
        assert target.best_scores == source.best_scores
        assert target.selection_state() == source.selection_state()


def test_step_accepts_bare_float_legacy(tmp_path):
    """Callers with their own loop (dex_scale) pass ``ep_rew`` positionally."""
    ck = _mgr(tmp_path)
    ck.step(0, 3.0, _StubAlgo())
    assert ck.best_reward == 3.0
    assert (tmp_path / "best_t.pth").exists()


def test_save_best_false_writes_only_latest(tmp_path):
    ck = _mgr(tmp_path, save_best=False)
    ck.step(0, {"Env/ep_rew_mean": 1.0}, _StubAlgo())
    assert not (tmp_path / "best_t.pth").exists()
    assert list(tmp_path.glob("last_t_*.pth"))


def test_save_best_after_gates_best(tmp_path):
    ck = _mgr(tmp_path, save_best_after=5)
    ck.step(0, {"Env/ep_rew_mean": 10.0}, _StubAlgo())
    assert not (tmp_path / "best_t.pth").exists()      # too early
    ck.step(5, {"Env/ep_rew_mean": 1.0}, _StubAlgo())
    assert (tmp_path / "best_t.pth").exists()           # eligible now


# ---------------------------------------------------------------------------
# Per-bucket best (the ADR use case)
# ---------------------------------------------------------------------------

def test_group_by_keeps_independent_best_per_bucket(tmp_path):
    pol = BestCheckpointPolicy(
        group_by=lambda m: int(m["Info/adr_level"]),
        score=lambda m: m["Info/success"],
        required_keys=("Info/adr_level", "Info/success"),
        suffix=lambda g: f"adr{g}",
    )
    ck = _mgr(tmp_path, best_policy=pol)
    algo = _StubAlgo()

    ck.step(0, {"Info/adr_level": 5, "Info/success": 0.3}, algo)
    ck.step(1, {"Info/adr_level": 6, "Info/success": 0.1}, algo)
    ck.step(2, {"Info/adr_level": 5, "Info/success": 0.5}, algo)  # improves adr5
    ck.step(3, {"Info/adr_level": 5, "Info/success": 0.4}, algo)  # worse adr5 → no

    # Buckets are independent (adr6's low score never blocks adr5) and a
    # grouped policy writes no unbucketed best_t.pth.
    assert (tmp_path / "best_adr5_t.pth").exists()
    assert (tmp_path / "best_adr6_t.pth").exists()
    assert not (tmp_path / "best_t.pth").exists()
    assert ck._best_score[5] == 0.5
    assert ck._best_score[6] == 0.1


# ---------------------------------------------------------------------------
# Skips and gates
# ---------------------------------------------------------------------------

def test_missing_required_key_skips_best_but_saves_latest(tmp_path):
    ck = _mgr(tmp_path)   # default reward policy requires Env/ep_rew_mean
    ck.step(0, {"Info/x": 1.0}, _StubAlgo())   # no reward key (no episode finished)
    assert not (tmp_path / "best_t.pth").exists()
    assert list(tmp_path.glob("last_t_*.pth"))   # latest still written


def test_min_score_gate(tmp_path):
    pol = BestCheckpointPolicy(
        score=lambda m: m["Info/s"], required_keys=("Info/s",), min_score=0.5)
    ck = _mgr(tmp_path, best_policy=pol)
    ck.step(0, {"Info/s": 0.2}, _StubAlgo())
    assert not (tmp_path / "best_t.pth").exists()
    ck.step(1, {"Info/s": 0.9}, _StubAlgo())
    assert (tmp_path / "best_t.pth").exists()


def test_bad_selector_skips_without_crashing(tmp_path):
    """A selector that reads a missing key warns once and skips — it must
    never take down a training run."""
    pol = BestCheckpointPolicy(score=lambda m: m["nope"])  # no required_keys guard
    ck = _mgr(tmp_path, best_policy=pol)
    ck.step(0, {"Env/ep_rew_mean": 1.0}, _StubAlgo())   # KeyError inside score()
    assert not (tmp_path / "best_t.pth").exists()
    assert list(tmp_path.glob("last_t_*.pth"))           # latest unaffected


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------

def test_smoothing_compares_ema_not_raw_spike(tmp_path):
    pol = BestCheckpointPolicy(
        score=lambda m: m["Info/s"], required_keys=("Info/s",), smoothing=0.5)
    ck = _mgr(tmp_path, best_policy=pol)
    algo = _StubAlgo()
    ck.step(0, {"Info/s": 1.0}, algo)   # ema = 1.0
    ck.step(1, {"Info/s": 3.0}, algo)   # ema = 0.5*3 + 0.5*1 = 2.0, NOT 3.0
    assert ck._best_score[None] == 2.0


def test_selection_state_roundtrip_preserves_recipient_high_water_mark(tmp_path):
    source = _mgr(tmp_path / "source")
    source.step(0, {"Env/ep_rew_mean": 3.0}, _StubAlgo())

    resumed = _mgr(tmp_path / "resumed")
    resumed.restore_selection_state(source.selection_state())
    resumed.step(1, {"Env/ep_rew_mean": 2.0}, _StubAlgo())

    assert resumed.best_reward == 3.0
    assert not (tmp_path / "resumed" / "best_t.pth").exists()


def test_selection_state_rejects_nonfinite_scores(tmp_path):
    manager = _mgr(tmp_path)
    with pytest.raises(ValueError, match="non-finite"):
        manager.restore_selection_state(
            {
                "version": 1,
                "best_score": {None: float("inf")},
                "best_ema": {},
                "last_reward": float("nan"),
                "last_periodic_update": -1,
            }
        )


def test_selection_revision_ignores_filename_reward_changes(tmp_path: Path) -> None:
    manager = _mgr(tmp_path, save_interval=100, save_best=False)
    algo = _StubAlgo()
    revision = manager.selection_revision

    assert manager.step(0, {}, algo) is None
    assert manager.step(1, {"Env/ep_rew_mean": float("nan")}, algo) is None
    assert manager.selection_revision == revision

    assert manager.step(2, 3.0, algo) is None
    assert manager.selection_revision == revision
    assert manager.selection_state()["last_reward"] == 3.0

    assert manager.step(3, 3.0, algo) is None
    assert manager.step(4, {}, algo) is None
    assert manager.step(5, {"Env/ep_rew_mean": float("nan")}, algo) is None
    assert manager.selection_revision == revision

    assert manager.step(6, 2.0, algo) is None
    assert manager.selection_revision == revision
    assert manager.selection_state()["last_reward"] == 2.0
    assert not list(tmp_path.glob("*.pth"))


def test_selection_revision_tracks_best_only_and_periodic_saves(tmp_path: Path) -> None:
    policy = BestCheckpointPolicy(score=lambda m: m["score"], required_keys=("score",))
    manager = _mgr(tmp_path, save_interval=4, best_policy=policy)
    algo = _StubAlgo()
    revision = manager.selection_revision

    assert manager.step(0, {"score": 3.0}, algo) is None
    assert (tmp_path / "best_t.pth").is_file()
    assert manager.selection_revision > revision
    revision = manager.selection_revision

    assert manager.step(1, {"score": 2.0}, algo) is None
    assert manager.step(2, {"score": 3.0}, algo) is None
    assert manager.selection_revision == revision

    periodic = manager.step(3, {"score": 2.0}, algo)
    assert periodic is not None and Path(periodic).is_file()
    assert manager.selection_revision > revision
    assert manager.selection_state()["last_periodic_update"] == 4
    revision = manager.selection_revision
    assert manager.save_final(4, algo) == periodic
    assert manager.selection_revision == revision


@pytest.mark.parametrize("min_score", [None, 10.0])
def test_selection_revision_captures_ema_with_a_real_save(
    tmp_path: Path, min_score: float | None,
) -> None:
    policy = BestCheckpointPolicy(
        score=lambda m: m["score"], required_keys=("score",),
        smoothing=0.5, min_score=min_score,
    )
    manager = _mgr(tmp_path, save_interval=100, best_policy=policy)
    algo = _StubAlgo()
    manager.step(0, {"score": 4.0}, algo)
    revision = manager.selection_revision
    saved_paths = set(tmp_path.glob("*.pth"))

    assert manager.step(1, {"score": 2.0}, algo) is None
    assert manager.selection_revision == revision
    assert manager.selection_state()["best_ema"] == {None: 3.0}
    assert set(tmp_path.glob("*.pth")) == saved_paths
    revision = manager.selection_revision

    assert manager.step(2, {"score": 3.0}, algo) is None
    assert manager.selection_revision == revision
    manager.save_final(3, algo)
    assert manager.selection_revision > revision
    assert manager.selection_state()["best_ema"] == {None: 3.0}


def test_selection_revision_restore_invalidates_without_changing_schema(tmp_path: Path) -> None:
    manager = _mgr(tmp_path, save_interval=100, save_best=False)
    state = {
        "version": 1,
        "best_score": {None: 5.0},
        "best_ema": {None: 3.0},
        "last_reward": 2.0,
        "last_periodic_update": 4,
    }
    revision = manager.selection_revision
    manager.restore_selection_state(state)
    assert manager.selection_revision > revision
    assert manager.selection_state() == state

    revision = manager.selection_revision
    manager.restore_selection_state(state)
    assert manager.selection_revision > revision
    assert manager.selection_state() == state

    revision = manager.selection_revision
    final_path = manager.save_final(4, _StubAlgo())
    assert Path(final_path).is_file()
    assert manager.selection_revision > revision
    assert manager.selection_state() == state


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def test_reward_selector_is_registered():
    pol = get_best_selector("reward")
    assert isinstance(pol, BestCheckpointPolicy)
    assert pol.group_by is None
    assert pol.required_keys == ("Env/ep_rew_mean",)
    assert pol.tag(None) == ""                    # global best is untagged
    assert get_best_selector("reward") is not pol  # fresh instance per call


def test_register_and_resolve_custom_selector():
    @register_best_selector("test_custom_adr_success")
    def _factory():
        return BestCheckpointPolicy(
            group_by=lambda m: round(m["Info/adr_level"]),
            score=lambda m: m["Info/in_success_region"],
            suffix=lambda g: f"adr{g}",
        )

    pol = get_best_selector("test_custom_adr_success")
    assert pol.score({"Info/in_success_region": 0.7}) == 0.7
    assert pol.group_by({"Info/adr_level": 5.4}) == 5
    assert pol.tag(5) == "adr5"


def test_unknown_selector_raises():
    with pytest.raises(KeyError, match="No best-checkpoint selector"):
        get_best_selector("definitely_not_registered_xyz")


# ---------------------------------------------------------------------------
# Resolver: bucketed #best:<tag>
# ---------------------------------------------------------------------------

def test_pick_pth_selects_exact_bucket():
    files = ["/x/best_t.pth", "/x/best_adr8_t.pth", "/x/latest_t.pth"]
    assert _pick_pth(files, "best", "adr8", source="t").endswith("best_adr8_t.pth")


def test_pick_pth_plain_best_and_latest():
    files = ["/x/best_t.pth", "/x/latest_t.pth"]
    assert _pick_pth(files, "best", None, source="t").endswith("best_t.pth")
    assert _pick_pth(files, "latest", None, source="t").endswith("latest_t.pth")


def test_pick_pth_none_when_empty():
    assert _pick_pth([], "best", None, source="t") is None


def test_resolve_group_tag_with_latest_raises():
    with pytest.raises(ValueError, match="only valid with '#best'"):
        resolve_checkpoint("wandb:example/project/run#latest:adr8")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize(
    "selector,expected",
    [
        ("latest", "latest_t.pth"),
        ("best", "best_t.pth"),
        ("best:adr8", "best_adr8_t.pth"),
        ("best:missing", "best_t.pth"),
    ],
)
def test_public_file_selection_uses_resolver_rules(selector, expected):
    from dex_rl.utils.checkpoint import select_checkpoint_file

    assert (
        select_checkpoint_file(["best_t.pth", "latest_t.pth", "best_adr8_t.pth"], selector)
        == expected
    )


@pytest.mark.parametrize("selector", ["other", "latest:adr8"])
def test_public_file_selection_rejects_invalid_selector(selector):
    from dex_rl.utils.checkpoint import select_checkpoint_file

    with pytest.raises(ValueError, match="invalid checkpoint selector"):
        select_checkpoint_file([], selector)


class _FakeFile:
    def __init__(self, name, log):
        self.name, self._log = name, log

    def download(self, root, replace=False):
        self._log.append((self.name, replace))
        p = os.path.join(root, self.name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"fresh")


class _FakeRun:
    def __init__(self, names):
        self.calls, self._names = [], names
        self.files_calls = 0

    def files(self):
        self.files_calls += 1
        return [_FakeFile(n, self.calls) for n in self._names]

    def logged_artifacts(self):
        return []


def _cache_dirs(tmp_path):
    nn_dir, cfg_dir = tmp_path / "nn", tmp_path / "configs"
    nn_dir.mkdir()
    cfg_dir.mkdir()
    (cfg_dir / "dex_rl_exp.yaml").write_text("algorithm: ppo\n")
    (nn_dir / "best_lvl50_x.pth").write_bytes(b"stale")
    return str(nn_dir), str(cfg_dir)


def test_cached_checkpoint_served_without_verify(tmp_path):
    from dex_rl.utils.checkpoint import _resolve_run_under_lock
    nn_dir, cfg_dir = _cache_dirs(tmp_path)
    run = _FakeRun(["nn/best_lvl50_x.pth"])
    out = _resolve_run_under_lock(run=run, run_id="r", nn_dir=nn_dir, cfg_dir=cfg_dir,
                                  prefer="best", group_tag="lvl50")
    assert out == os.path.join(nn_dir, "best_lvl50_x.pth") and run.files_calls == 0
    assert open(out, "rb").read() == b"stale"


def test_explicit_selector_refreshes_stale_cached_checkpoint(tmp_path):
    from dex_rl.utils.checkpoint import _resolve_run_under_lock
    nn_dir, cfg_dir = _cache_dirs(tmp_path)
    run = _FakeRun(["nn/best_lvl50_x.pth", "nn/latest_x.pth"])
    out = _resolve_run_under_lock(run=run, run_id="r", nn_dir=nn_dir, cfg_dir=cfg_dir,
                                  prefer="best", group_tag="lvl50", verify_remote=True)
    assert out == os.path.join(nn_dir, "best_lvl50_x.pth")
    assert run.files_calls == 1 and run.calls == [("nn/best_lvl50_x.pth", True)]
    assert open(out, "rb").read() == b"fresh"


def test_resolve_checkpoint_marks_explicit_selector(monkeypatch, tmp_path):
    """``#best:lvl50`` reaches _resolve_run_under_lock with verify_remote=True; a bare ref does not."""
    import dex_rl.utils.checkpoint as ck
    seen = {}

    def fake_under_lock(**kw):
        seen.update(kw)
        return "x.pth"

    class _Api:
        def run(self, path):
            return _FakeRun([])

    monkeypatch.setattr(ck, "_resolve_run_under_lock", fake_under_lock)
    import wandb
    monkeypatch.setattr(wandb, "Api", lambda *a, **k: _Api())
    monkeypatch.setattr(ck.os, "makedirs", lambda *a, **k: None)
    ck.resolve_checkpoint("wandb:e/p/r#best:lvl50")
    assert seen["verify_remote"] is True and seen["prefer"] == "best" and seen["group_tag"] == "lvl50"
    ck.resolve_checkpoint("wandb:e/p/r")
    assert seen["verify_remote"] is False and seen["prefer"] == "latest"
