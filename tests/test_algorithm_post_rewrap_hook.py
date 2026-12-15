"""Unit tests for ``Algorithm.add_post_rewrap_hook`` / ``post_rewrap_hooks``.

These verify the hook contract that external layers (e.g. dex_scale's
``GPUPolicyManager``) depend on:

  1. Registered hooks fire AFTER a successful rewrap transition.
  2. They DON'T fire on iterations where the active set is unchanged
     (the common path).
  3. A hook raising doesn't break the training loop or block other
     hooks from running.
  4. Multiple hooks all fire, in registration order.
  5. The hook receives the transitioned attr name and the iter count.
"""
from __future__ import annotations

import types

import pytest
import torch.nn as nn

from dex_rl.core.algorithm import Algorithm
from dex_rl.utils.distributed import DistributedConfig, DistributedContext, TrainableModule


class _StubAlgo(Algorithm):
    """Minimal concrete Algorithm for testing the rewrap-hook plumbing.

    Doesn't implement any actual training — we just need the
    ``_maybe_rewrap_distributed`` machinery wired up.
    """

    def __init__(self, policy: nn.Module, *, finetune_after: int = 5):
        # Skip Algorithm.__init__ — most of it isn't needed here and
        # would require building a full experiment config.  Set only
        # what _maybe_rewrap_distributed reads.
        self.policy = policy
        self._update_count = 0
        self._finetune_after = finetune_after
        self._distributed_records = []
        self.dist = DistributedContext(device="cpu", world_size=1)  # wrap = no-op

        # Simulate a phase schedule on the policy's "head" submodule
        # so a rewrap transition happens at finetune_after.
        cfg = DistributedConfig(
            trainable_modules=[
                TrainableModule(policy.body),
                TrainableModule(policy.head, finetune_after=finetune_after),
            ]
        )
        # Stash so distributed_config() returns it for "policy".
        self._test_cfg = cfg
        # Initial wrap (mimics what _wrap_distributed would do).
        active = self._apply_distributed_freeze(policy, cfg, 0)
        self._distributed_records.append(
            {"attr_name": "policy", "active_set": active}
        )

    def distributed_config(self, attr_name: str) -> DistributedConfig:
        return self._test_cfg

    def update(self) -> dict:
        # Not exercised in these tests.
        raise NotImplementedError


def _make_policy() -> nn.Module:
    p = nn.Module()
    p.body = nn.Linear(4, 8)
    p.head = nn.Linear(8, 2)
    return p


def test_post_rewrap_hooks_lazy_init():
    """``post_rewrap_hooks`` returns an empty list before any hook is
    registered — the property auto-initializes."""
    algo = _StubAlgo(_make_policy())
    assert algo.post_rewrap_hooks == []


def test_post_rewrap_hook_fires_on_transition():
    """When ``_maybe_rewrap_distributed`` crosses a ``finetune_after``
    threshold, registered hooks are invoked with (attr_name, iter)."""
    algo = _StubAlgo(_make_policy(), finetune_after=5)
    calls = []
    algo.add_post_rewrap_hook(lambda a, i: calls.append((a, i)))

    # Iter 0..4: head still frozen — no transition, no hook fires.
    for i in range(5):
        algo._maybe_rewrap_distributed(i)
    assert calls == [], (
        f"Hook fired on iters before the transition: {calls}"
    )

    # Iter 5: head crosses finetune_after → transition → hook fires.
    algo._maybe_rewrap_distributed(5)
    assert calls == [("policy", 5)], (
        f"Expected exactly one hook call at iter 5, got {calls}"
    )

    # Iter 6+: active set stable — no further hook calls.
    for i in range(6, 10):
        algo._maybe_rewrap_distributed(i)
    assert calls == [("policy", 5)], (
        f"Hook fired on iter > transition (active set stable): {calls}"
    )


def test_a_rewrap_after_a_recording_is_refused():
    """A replay re-runs the kernels it recorded, not autograd, so a parameter that turns trainable
    after a recording would never be trained by the replays (and under DDP the recording holds the
    old wrapper's reducer); a freeze-schedule transition after a recording raises instead, in a
    single process as much as under DDP. Before the transition, and before anything was recorded,
    nothing is refused."""
    algo = _StubAlgo(_make_policy(), finetune_after=3)
    algo.step_runner = types.SimpleNamespace(captured=True)
    algo._maybe_rewrap_distributed(2)  # no transition yet: nothing to refuse
    with pytest.raises(RuntimeError, match="after the first recording"):
        algo._maybe_rewrap_distributed(3)
    algo.step_runner = types.SimpleNamespace(captured=False)
    algo._maybe_rewrap_distributed(3)  # nothing recorded: the re-wrap proceeds


def test_multiple_hooks_fire_in_order():
    """Multiple hooks registered → all fire on a transition, in the
    order they were added."""
    algo = _StubAlgo(_make_policy(), finetune_after=3)
    order = []
    algo.add_post_rewrap_hook(lambda a, i: order.append("a"))
    algo.add_post_rewrap_hook(lambda a, i: order.append("b"))
    algo.add_post_rewrap_hook(lambda a, i: order.append("c"))

    algo._maybe_rewrap_distributed(3)
    assert order == ["a", "b", "c"], (
        f"Hook fire order incorrect: {order}"
    )


def test_hook_exception_does_not_block_other_hooks(caplog):
    """A hook raising an exception is caught and logged at ERROR level;
    subsequent hooks still run, and the training loop continues."""
    import logging as _logging
    algo = _StubAlgo(_make_policy(), finetune_after=2)
    ran = []

    def bad_hook(a, i):
        ran.append("bad")
        raise RuntimeError("intentional test failure")

    def good_hook(a, i):
        ran.append("good")

    algo.add_post_rewrap_hook(bad_hook)
    algo.add_post_rewrap_hook(good_hook)

    with caplog.at_level(_logging.ERROR, logger="dex_rl.core.algorithm"):
        # Must not raise.
        algo._maybe_rewrap_distributed(2)

    assert ran == ["bad", "good"], (
        f"Bad hook's exception blocked subsequent hooks: {ran}"
    )
    # The exception must have been logged so silent failures are
    # impossible — diagnosing a stuck training run depends on this.
    assert any(
        "post-rewrap hook raised" in rec.message and rec.levelno >= _logging.ERROR
        for rec in caplog.records
    ), (
        f"Expected an ERROR-level log entry about the failed hook, got "
        f"records: {[(r.levelname, r.message) for r in caplog.records]}"
    )


def test_hook_receives_correct_attr_and_iter():
    """The hook signature carries the attribute name that just
    rewrapped and the current iter count."""
    algo = _StubAlgo(_make_policy(), finetune_after=7)
    received = []
    algo.add_post_rewrap_hook(
        lambda attr_name, iter_count: received.append({
            "attr_name": attr_name, "iter_count": iter_count,
        })
    )
    algo._maybe_rewrap_distributed(7)
    assert received == [{"attr_name": "policy", "iter_count": 7}], (
        f"Hook received unexpected args: {received}"
    )


def test_add_hook_returns_none_no_chain():
    """The add method has no return value (it's a registration side
    effect, not a builder pattern). This guards against callers
    accidentally relying on a return value."""
    algo = _StubAlgo(_make_policy())
    result = algo.add_post_rewrap_hook(lambda a, i: None)
    assert result is None
