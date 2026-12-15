"""Unlimited playback must prove a window can open: before boot and at runtime."""

import sys
from argparse import Namespace
from types import ModuleType, SimpleNamespace

import pytest

from dex_rl.utils.launch import build_play_parser, validate_play_limits
from dex_rl.utils.play import interactive_viewers


def _unbounded(**changes: object) -> Namespace:
    # The launcher's own attribute set: no ``headless`` option exists on the parser.
    args = Namespace(num_episodes=0, max_steps=0, visualizer=None, livestream=-1, xr=False)
    vars(args).update(changes)
    return args


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ("HEADLESS", "LIVESTREAM", "DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    return monkeypatch


@pytest.mark.parametrize("visualizers", [None, [], ["kit"]])
def test_headless_unbounded_rejected_before_checkpoint_resolution(
    clean_env: pytest.MonkeyPatch, visualizers: list[str] | None,
) -> None:
    clean_env.setenv("HEADLESS", "1")
    with pytest.raises(ValueError, match="--viz"):
        validate_play_limits(_unbounded(visualizer=visualizers))


def test_newton_without_display_rejected_before_boot(clean_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="with a display"):
        validate_play_limits(_unbounded(visualizer=["newton_gl"]))
    clean_env.setenv("HEADLESS", "1")
    with pytest.raises(ValueError, match="with a display"):
        validate_play_limits(_unbounded(visualizer=["kit", "newton_rtx"]))


@pytest.mark.parametrize(
    "changes, env",
    [
        ({"num_episodes": 2}, {"HEADLESS": "1"}),
        ({"max_steps": 100}, {"HEADLESS": "1"}),
        ({"visualizer": ["newton_gl"]}, {"HEADLESS": "1", "DISPLAY": ":0"}),
        ({"visualizer": ["kit", "newton_gl"]}, {"HEADLESS": "1", "DISPLAY": ":0"}),
        ({"visualizer": ["rerun"]}, {"HEADLESS": "1"}),
        ({"livestream": 1}, {"HEADLESS": "1"}),
        ({"livestream": -1}, {"HEADLESS": "1", "LIVESTREAM": "2"}),
        ({"xr": True}, {"HEADLESS": "1"}),
        ({}, {}),
    ],
)
def test_bounded_or_potentially_interactive_play_can_launch(
    clean_env: pytest.MonkeyPatch, changes: dict[str, object], env: dict[str, str],
) -> None:
    for name, value in env.items():
        clean_env.setenv(name, value)
    validate_play_limits(_unbounded(**changes))


def test_newton_display_rule_is_linux_only(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setattr(sys, "platform", "darwin")
    validate_play_limits(_unbounded(visualizer=["newton_gl"]))


def test_real_play_parser_reaches_the_limit_check(clean_env: pytest.MonkeyPatch) -> None:
    app = pytest.importorskip("isaaclab.app")
    parser = build_play_parser()
    app.AppLauncher.add_app_launcher_args(parser)
    argv = ["--task", "T", "--checkpoint", "c.pth", "--num_episodes", "0", "--max_steps", "0"]
    clean_env.setenv("HEADLESS", "1")
    args, _ = parser.parse_known_args(argv)
    with pytest.raises(ValueError, match="--viz"):
        validate_play_limits(args)
    clean_env.setenv("DISPLAY", ":0")
    args, _ = parser.parse_known_args(argv + ["--viz", "newton_gl"])
    validate_play_limits(args)


def test_runtime_excludes_headless_kit_and_offscreen_viewers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class KitVisualizer:
        cfg = SimpleNamespace(headless=False)

    module = ModuleType("isaaclab_visualizers.kit.kit_visualizer")
    module.KitVisualizer = KitVisualizer
    monkeypatch.setitem(sys.modules, module.__name__, module)
    kit = KitVisualizer()
    window = SimpleNamespace(cfg=SimpleNamespace(headless=False), _runtime_headless=False)
    offscreen = SimpleNamespace(cfg=SimpleNamespace(headless=True), _runtime_headless=True)
    # Newton without DISPLAY: cfg says windowed, the viewer resolved to EGL offscreen.
    displayless_newton = SimpleNamespace(cfg=SimpleNamespace(headless=False), _runtime_headless=True)
    browser_sink = SimpleNamespace(cfg=SimpleNamespace())
    assert interactive_viewers([kit, offscreen, displayless_newton, window], kit_has_gui=False) == (window,)
    assert interactive_viewers([kit, offscreen, displayless_newton], kit_has_gui=False) == ()
    assert interactive_viewers([kit], kit_has_gui=True) == (kit,)
    assert interactive_viewers([browser_sink], kit_has_gui=False) == (browser_sink,)
