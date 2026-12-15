"""``TrainingEnv.step`` translates ``info["final_obs"]`` like the step's observation, and with
``final_keys`` emits the ``final_<key>`` per-step fields the replay ring declares.

An auto-resetting env reports the observation a finished episode ended on in its raw layout, and
the replay ring stores it next to ``obs`` (``truncation_bootstrap: terminal_obs``), so it takes the
same policy split, dtype and ``clip_obs`` as every stored observation — and leaves the cached critic
split describing the step's observation.
"""
import pytest
import torch

from dex_rl.utils.env import TrainingEnv

N = 4


class _Space:
    def __init__(self, spaces):
        self.spaces = spaces


class _Box:
    pass


class _IsaacLayoutEnv:
    """``{"policy": (N, 3), "critic": (N, 2)}`` (Box policy/critic pair), with
    ``final_obs`` in the same raw layout, in float64 and past any clip."""

    def __init__(self):
        self.num_envs = N
        self.single_observation_space = _Space({"policy": _Box(), "critic": _Box()})
        self.observation_space = self.single_observation_space
        self.action_space = None

    def reset(self):
        return {"policy": torch.zeros(N, 3), "critic": torch.zeros(N, 2)}, {}

    def step(self, action):
        obs = {"policy": torch.full((N, 3), 2.0), "critic": torch.full((N, 2), 7.0)}
        final = {"policy": torch.full((N, 3), 40.0, dtype=torch.float64),
                 "critic": torch.full((N, 2), -40.0)}
        return (obs, torch.zeros(N), torch.zeros(N, dtype=torch.bool),
                torch.ones(N, dtype=torch.bool), {"final_obs": final, "other": 1})


class _PerKeyEnv:
    """Per-key dict obs split by ``obs_groups`` (dex), ``final_obs`` per key too."""

    def __init__(self):
        self.num_envs = N
        self.observation_space = None
        self.action_space = None

    def reset(self):
        return {"a": torch.zeros(N, 2), "b": torch.zeros(N, 1), "s": torch.zeros(N, 3)}, {}

    def step(self, action):
        obs = {"a": torch.full((N, 2), 0.5), "b": torch.full((N, 1), -0.5),
               "s": torch.full((N, 3), 6.0)}
        final = {"a": torch.full((N, 2), 3.0), "b": torch.full((N, 1), -3.0),
                 "s": torch.full((N, 3), 9.0)}
        return (obs, torch.zeros(N), torch.zeros(N, dtype=torch.bool),
                torch.ones(N, dtype=torch.bool), {"final_obs": final})


def test_final_obs_is_split_renamed_cast_and_clipped_like_the_observation():
    env = TrainingEnv(_IsaacLayoutEnv(), clip_obs=5.0)
    env.reset()
    obs, *_, info = env.step(torch.zeros(N, 1))
    final = info["final_obs"]
    # Same key space as the stored observation (the raw ``policy`` key plus its ``obs``
    # alias), no critic key, float32, clamped to ±clip_obs.
    assert set(final) == set(obs) == {"policy", "obs"}
    for k in final:
        assert final[k].dtype == torch.float32
        assert torch.equal(final[k], torch.full((N, 3), 5.0))
    assert torch.equal(obs["obs"], torch.full((N, 3), 2.0))
    # The critic split still describes the step's observation, not the terminal one.
    assert torch.equal(env.critic_obs, torch.full((N, 2), 7.0))
    # Other info entries pass through.
    assert info["other"] == 1


@pytest.mark.parametrize("clip", [None, 1.0])
def test_final_obs_keeps_only_the_policy_keys_of_the_obs_groups_split(clip):
    groups = {"obs": ["a", "b"], "states": ["s"]}
    env = TrainingEnv(_PerKeyEnv(), obs_groups=groups, clip_obs=clip)
    env.reset()
    obs, *_, info = env.step(torch.zeros(N, 1))
    final = info["final_obs"]
    assert set(final) == set(obs) == {"a", "b"}
    bound = clip if clip is not None else 3.0
    assert torch.equal(final["a"], torch.full((N, 2), bound))
    assert torch.equal(final["b"], torch.full((N, 1), -bound))
    assert torch.equal(env.critic_obs, torch.full((N, 3), 6.0))


def test_step_info_without_final_obs_is_returned_as_is():
    class _NoFinal(_PerKeyEnv):
        def step(self, action):
            out = super().step(action)
            return (*out[:-1], {"aux_info": {}})

    env = TrainingEnv(_NoFinal(), obs_groups={"obs": ["a", "b"], "states": ["s"]})
    env.reset()
    *_, info = env.step(torch.zeros(N, 1))
    assert info == {"aux_info": {}}


class _ReportingEnv(_PerKeyEnv):
    """``_PerKeyEnv`` with a scripted done pattern and a switchable ``final_obs`` report:
    env 0 truncates, env 1 terminates, the rest run on."""

    def __init__(self, report: bool = True):
        super().__init__()
        self.report = report

    def step(self, action):
        obs = {"a": torch.full((N, 2), 0.5), "b": torch.full((N, 1), -0.5), "s": torch.full((N, 3), 6.0)}
        terminated = torch.zeros(N, dtype=torch.bool)
        truncated = torch.zeros(N, dtype=torch.bool)
        truncated[0], terminated[1] = True, True
        info = {"aux_info": {}}
        if self.report:
            info["final_obs"] = {"a": torch.full((N, 2), 3.0), "b": torch.full((N, 1), -3.0),
                                 "s": torch.full((N, 3), 9.0)}
        return obs, torch.zeros(N), terminated, truncated, info


GROUPS = {"obs": ["a", "b"], "states": ["s"]}


def test_final_keys_emit_the_observation_each_transition_led_to():
    """With ``final_keys`` the wrapper emits ``info["final_<key>"]``: the report (through the
    policy split and clip) on every finished env's row -- terminated or truncated -- and the
    step's own successor elsewhere; nothing else in ``info`` changes."""
    env = TrainingEnv(_ReportingEnv(), obs_groups=GROUPS, clip_obs=2.0, final_keys=["a", "b"])
    env.reset()
    obs, _, terminated, truncated, info = env.step(torch.zeros(N, 1))
    ended = terminated | truncated
    for k, width in (("a", 2), ("b", 1)):
        emitted = info["fields"][f"final_{k}"]
        assert emitted.shape == (N, width) and emitted.dtype == torch.float32
        sign = 1.0 if k == "a" else -1.0
        assert torch.equal(emitted[ended], torch.full((2, width), sign * 2.0))    # the clipped report
        assert torch.equal(emitted[~ended], obs[k][~ended])                      # the successor
    assert "final_s" not in info["fields"] and info["aux_info"] == {}
    assert not [k for k in info if k.startswith("final_") and k != "final_obs"]   # nothing at top level
    env.check_final_obs_reported()                                              # nothing missing


def test_without_final_keys_nothing_is_emitted():
    env = TrainingEnv(_ReportingEnv(), obs_groups=GROUPS)
    env.reset()
    *_, info = env.step(torch.zeros(N, 1))
    assert "fields" not in info and not [k for k in info if k.startswith("final_") and k != "final_obs"]
    env.check_final_obs_reported()


def test_final_keys_without_a_report_emit_the_successor_and_flag_the_truncation():
    """Isaac Lab 3 carries no ``final_obs`` until the first reset: the successor is emitted and
    a truncation on such a step is remembered on the device; the once-per-rollout check reads it
    and names whether the key was ever seen."""
    env = TrainingEnv(_ReportingEnv(report=False), obs_groups=GROUPS, final_keys=["a", "b"])
    env.reset()
    obs, *_, info = env.step(torch.zeros(N, 1))
    assert torch.equal(info["fields"]["final_a"], obs["a"]) and torch.equal(info["fields"]["final_b"], obs["b"])
    with pytest.raises(RuntimeError, match="never carried final_obs"):
        env.check_final_obs_reported()
    seen_once = TrainingEnv(_ReportingEnv(report=True), obs_groups=GROUPS, final_keys=["a"])
    seen_once.reset()
    seen_once.step(torch.zeros(N, 1))
    seen_once.env.report = False
    seen_once.step(torch.zeros(N, 1))
    with pytest.raises(RuntimeError, match="a truncated step's info lacked final_obs"):
        seen_once.check_final_obs_reported()


def test_final_keys_reject_a_missing_key_a_mis_batched_report_and_a_non_policy_key():
    class _Miskeyed(_ReportingEnv):
        def step(self, action):
            out = super().step(action)
            out[-1]["final_obs"] = {"a": out[-1]["final_obs"]["a"], "s": out[-1]["final_obs"]["s"]}
            return out

    class _Misbatched(_ReportingEnv):
        def step(self, action):
            out = super().step(action)
            out[-1]["final_obs"]["a"] = out[-1]["final_obs"]["a"][0]
            return out

    env = TrainingEnv(_Miskeyed(), obs_groups=GROUPS, final_keys=["a", "b"])
    env.reset()
    with pytest.raises(KeyError, match=r"no final_obs\['b'\]"):
        env.step(torch.zeros(N, 1))
    env = TrainingEnv(_Misbatched(), obs_groups=GROUPS, final_keys=["a"])
    env.reset()
    with pytest.raises(ValueError, match=r"final_obs'\]\['a'\] has shape"):
        env.step(torch.zeros(N, 1))
    env = TrainingEnv(_ReportingEnv(), obs_groups=GROUPS, final_keys=["s"])
    env.reset()
    with pytest.raises(KeyError, match="only for policy obs keys"):
        env.step(torch.zeros(N, 1))


def test_final_keys_can_be_set_once_before_the_first_step():
    """A host that builds the wrapper before it knows the declarations (dex-scale learns the
    field names from storage after attaching) hands the list over with ``set_final_keys``;
    the constructor path is the same call. A different list, or any call after the first step,
    is refused -- the emitted fields are part of the declaration the ring was built with."""
    env = TrainingEnv(_ReportingEnv(), obs_groups=GROUPS)
    env.set_final_keys(["a"])
    env.set_final_keys(["a"])                                 # the same list again is fine
    with pytest.raises(ValueError, match="would change the list"):
        env.set_final_keys(["a", "b"])
    env.reset()
    *_, info = env.step(torch.zeros(N, 1))
    assert set(info["fields"]) == {"final_a"}
    with pytest.raises(RuntimeError, match="after the first step"):
        env.set_final_keys(["a", "b"])
    late = TrainingEnv(_ReportingEnv(), obs_groups=GROUPS)
    late.reset()
    late.step(torch.zeros(N, 1))
    with pytest.raises(RuntimeError, match="after the first step"):
        late.set_final_keys(["a"])
