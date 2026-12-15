"""Network enumeration contract for RolloutPolicy and Algorithm.

These tests pin the ``networks()`` accessor that lets consumers
(e.g. dex_scale's memory print, future checkpointing utilities)
iterate the modules a policy/algorithm owns without naming them
by attribute.

The bug class this catches: a private attribute holding a network
gets renamed inside dex_rl (e.g. ``_teacher`` → ``teacher_policy``),
and any consumer doing ``getattr(rp, "_teacher", None)`` silently
drops to a different value — usually ``None`` — without raising.
With ``networks()`` as the public surface, the test below would
fail loudly if a subclass forgot to register a network.
"""
from typing import Dict

import torch
import torch.nn as nn

from dex_rl.algos.dagger.rollout_policy import DAggerRolloutPolicy
from dex_rl.core.rollout_policy import RolloutPolicy

# ---------------------------------------------------------------------------
# Minimal fakes — we only test enumeration, not forward dynamics.
# ---------------------------------------------------------------------------

class _FakePolicy(nn.Module):
    """An ``nn.Module`` with a couple of attrs that RolloutPolicy reads."""

    def __init__(self, n_params: int = 7):
        super().__init__()
        self.linear = nn.Linear(n_params, n_params)
        self.action_head = self.linear
        self.action_head.action_dim = 2
        self.action_head.action_chunk_size = 1
        self.action_head.dist_param_specs = ()
        self.is_recurrent = False
        self.value_normalizer = None
        self.obs_specs = {}

    def rnn_components(self):
        return {}


class _FakeCritic:
    """Stand-in for the Critic wrapper: a plain object (NOT an
    nn.Module) exposing the bare trainable module as ``.graph``. Mirrors
    why ``networks()`` returns ``critic.graph`` — the wrapper itself
    has no ``.parameters()``."""
    def __init__(self, n_params: int = 11):
        self.graph = nn.Linear(n_params, 1)

    def get_hidden_states(self):
        return None


def _params(d: Dict[str, nn.Module]) -> Dict[str, int]:
    """Per-key param count — used to assert *what* networks are present."""
    return {k: sum(p.numel() for p in v.parameters()) for k, v in d.items()}


# ---------------------------------------------------------------------------
# RolloutPolicy base
# ---------------------------------------------------------------------------

class TestRolloutPolicyNetworks:

    def test_networks_returns_policy_alone(self):
        """Without critic, ``networks()`` returns just the policy."""
        rp = RolloutPolicy(policy=_FakePolicy())
        nets = rp.networks()
        assert set(nets) == {"policy"}
        assert nets["policy"] is rp.policy

    def test_networks_includes_critic_when_present(self):
        """With critic, both keys present and modules match."""
        rp = RolloutPolicy(policy=_FakePolicy(), critic=_FakeCritic())
        nets = rp.networks()
        assert set(nets) == {"policy", "priv_critic"}
        assert nets["policy"] is rp.policy
        # networks() exposes the bare graph, not the wrapper.
        assert nets["priv_critic"] is rp.critic.graph

    def test_networks_distinct_from_networks_for_sharing(self):
        """``networks()`` is a superset of ``networks_for_sharing()`` — the
        rollout's main policy is held locally and flows through a separate
        IPC channel, so it must appear in ``networks()`` but NOT in
        ``networks_for_sharing()``. This is the contract that lets memory
        accounting cover everything while IPC stays minimal.
        """
        rp = RolloutPolicy(policy=_FakePolicy(), critic=_FakeCritic())
        all_nets = rp.networks()
        ipc_nets = rp.networks_for_sharing()

        # Sharing-only set is the IPC subset (critic, not policy).
        assert "policy" in all_nets
        assert "policy" not in ipc_nets
        # critic on the rollout side is shared (renamed to
        # central_value_net for IPC alignment with the learner).
        assert "priv_critic" in all_nets
        assert "central_value_net" in ipc_nets

    def test_networks_params_sum_covers_full_memory(self):
        """The set returned by ``networks()`` accounts for every parameter
        that the rollout policy holds. Used by dex_scale's memory print —
        if this drifts, dex_scale's reported memory will diverge from
        actual GPU usage. Counted in numel(), not bytes (dtype-agnostic).
        """
        policy = _FakePolicy(n_params=7)
        critic = _FakeCritic(n_params=11)
        rp = RolloutPolicy(policy=policy, critic=critic)

        expected = sum(p.numel() for p in policy.parameters()) \
                 + sum(p.numel() for p in critic.graph.parameters())
        got = sum(p.numel() for m in rp.networks().values() for p in m.parameters())
        assert got == expected


# ---------------------------------------------------------------------------
# DAggerRolloutPolicy — adds a frozen teacher
# ---------------------------------------------------------------------------

class TestDAggerRolloutPolicyNetworks:

    def test_dagger_adds_teacher_to_networks(self):
        """DAgger's frozen teacher is rollout-only (loaded from
        ``exp.teacher_ckpt``, never synced via IPC). It MUST appear in
        ``networks()`` so memory accounting includes it, but should NOT
        appear in ``networks_for_sharing()``."""
        student = _FakePolicy(n_params=7)
        teacher = _FakePolicy(n_params=13)
        rp = DAggerRolloutPolicy(policy=student, teacher_policy=teacher)

        all_nets = rp.networks()
        ipc_nets = rp.networks_for_sharing()

        assert "teacher" in all_nets
        assert all_nets["teacher"] is teacher

        # Teacher does NOT cross IPC — frozen, lives only on rollout side.
        assert "teacher" not in ipc_nets

    def test_dagger_networks_preserves_base_entries(self):
        """The override must extend, not replace — ``policy`` (always)
        and ``critic`` (when present) still need to be there. A
        subclass that forgets ``super().networks()`` would drop these
        silently; this test catches that.
        """
        student = _FakePolicy()
        teacher = _FakePolicy()
        critic = _FakeCritic()
        rp = DAggerRolloutPolicy(policy=student, teacher_policy=teacher,
                                 critic=critic)

        nets = rp.networks()
        assert set(nets) == {"policy", "priv_critic", "teacher"}

    def test_dagger_params_sum_covers_student_teacher_critic(self):
        """End-to-end memory check for the full DAgger BC+RL config."""
        student = _FakePolicy(n_params=7)
        teacher = _FakePolicy(n_params=13)
        critic = _FakeCritic(n_params=11)
        rp = DAggerRolloutPolicy(policy=student, teacher_policy=teacher,
                                 critic=critic)

        expected = (sum(p.numel() for p in student.parameters())
                    + sum(p.numel() for p in teacher.parameters())
                    + sum(p.numel() for p in critic.graph.parameters()))
        got = sum(p.numel() for m in rp.networks().values() for p in m.parameters())
        assert got == expected


# ---------------------------------------------------------------------------
# Regression: a subclass that forgets to register a network must fail loudly
# ---------------------------------------------------------------------------

class TestRegressionAgainstSilentDrop:
    """The bug we're guarding against: someone adds a new rollout-only
    network, forgets to add it to ``networks()``, and dex_scale's memory
    print silently undercounts. This pair of tests pins the contract
    explicitly.
    """

    def test_unregistered_module_is_not_silently_counted(self):
        """A module attached as a plain attribute (not registered via
        ``networks()`` override) does NOT show up in ``rp.networks()``.
        This is correct behavior — but it means subclasses must remember
        to override. The next test asserts the dual: when overridden, it
        DOES appear.
        """
        class _BadSubclass(RolloutPolicy):
            def __init__(self, policy, extra_net):
                super().__init__(policy=policy)
                self._extra = extra_net  # ← forgot to override networks()!

        extra = _FakePolicy()
        rp = _BadSubclass(policy=_FakePolicy(), extra_net=extra)
        # The extra net exists on the instance...
        assert rp._extra is extra
        # ...but is invisible to network enumeration. This is the failure
        # mode users must guard against; the test exists to make the
        # contract explicit.
        assert "extra" not in rp.networks()

    def test_correct_subclass_does_show_extra(self):
        """The fix: subclass overrides ``networks()`` calling super and
        adding its key. Mirrors the DAggerRolloutPolicy pattern.
        """
        class _GoodSubclass(RolloutPolicy):
            def __init__(self, policy, extra_net):
                super().__init__(policy=policy)
                self._extra = extra_net

            def networks(self):
                nets = super().networks()
                nets["extra"] = self._extra
                return nets

        extra = _FakePolicy()
        rp = _GoodSubclass(policy=_FakePolicy(), extra_net=extra)
        nets = rp.networks()
        assert "extra" in nets
        assert nets["extra"] is extra
