"""Micro-batches: the minibatch's gradient step, taken a few rows at a time."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

from dex_rl.algos.dagger import DAgger
from dex_rl.algos.losses import AuxLossConfig
from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.core.losses import Loss, LossRegistry
from dex_rl.core.optimizer_step import OptimizerStep
from dex_rl.models.critics import critic as critic_module
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.microbatch import (
    WHOLE_MINIBATCH_PREFIX,
    check_micro_batches_cut,
    merge_part_metrics,
    micro_batch_samples,
    split_minibatch,
)
from tests.fixtures import (
    make_critic,
    make_lstm_policy,
    make_policy,
    make_policy_cfg,
    make_policy_with_aux,
    make_rnd_cfg,
)
from tests.helpers import end_rollout, rollout_step

OBS, ACTION, CRITIC_OBS, ENVS, HORIZON = 4, 2, 5, 8, 4
ROWS = ENVS * HORIZON
AUX = 3


def _ppo(
    micro: int | None,
    critic_micro: int | None,
    *,
    minibatch: int = 16,
    dist_ctx: DistributedContext | None = None,
    policy: Callable[[], ComposedPolicy] | None = None,
    aux_spec: list[AuxLossConfig] | None = None,
    **overrides,
) -> PPO:
    torch.manual_seed(0)
    policy = make_policy(OBS, ACTION, hidden_dims=[16]) if policy is None else policy()
    buffer = SlotBuffer(horizon=HORIZON, slots_per_round=ENVS, device="cpu")
    cfg = {
        "obs_shape": (OBS,),
        "action_shape": (ACTION,),
        "critic_obs_shape": (CRITIC_OBS,),
        "num_envs": ENVS,
        "device": "cpu",
        "minibatch_size": minibatch,
        "micro_batch_size": micro,
        "num_epochs": 2,
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-2},
        "normalization": {"obs": {"enabled": True, "clip": 5.0}},
        **overrides,
    }
    critic_cfg = {
        "minibatch_size": minibatch,
        "micro_batch_size": critic_micro,
        "num_epochs": 2,
        "normalize_input": True,
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-2},
        "obs_specs": {"critic_obs": {"shape": [CRITIC_OBS], "dtype": "float32"}},
    }
    return PPO(
        policy,
        buffer,
        cfg,
        critic=make_critic(CRITIC_OBS),
        critic_cfg=critic_cfg,
        dist_ctx=dist_ctx,
        aux_spec=aux_spec,
    )


def _update(
    algo: PPO,
    data_seed: int = 1,
    *,
    done: Tensor | None = None,
) -> dict[str, float]:
    """One rollout of fixed random data, then one update with a fixed minibatch order.

    Args:
        algo: The learner.
        data_seed: Seeds the rollout's rows.
        done: The steps that end an episode (HORIZON, ENVS); none by default. An auxiliary
            label is usable where its step is not done.
    """
    torch.manual_seed(data_seed)
    done = torch.zeros(HORIZON, ENVS, dtype=torch.bool) if done is None else done
    for step in range(HORIZON):
        info = None
        if algo.rollout_policy.aux_target_shapes:
            # Targets on unequal scales, so that a running normalization weighs them apart.
            target = torch.randn(ENVS, AUX) * torch.tensor([1.0, 5.0, 0.2])
            info = {"aux_info": {"object_pos": target}}
        rollout_step(
            algo,
            {"obs": torch.randn(ENVS, OBS)},
            torch.randn(ENVS),
            done[step],
            info=info,
            critic_obs=torch.randn(ENVS, CRITIC_OBS),
        )
    end_rollout(algo, {"obs": torch.randn(ENVS, OBS)}, torch.randn(ENVS, CRITIC_OBS))
    torch.manual_seed(2)
    return algo.update()


def _ragged_rows() -> Tensor:
    """A usable-row mask (HORIZON, ENVS) whose micro-batches of four rows hold unequal counts.

    The training view is env-major, so a micro-batch of four is one env's rows: none of env 0's
    is usable, three of each of envs 1 to 3, and every one of the rest.
    """
    usable = torch.ones(HORIZON, ENVS, dtype=torch.bool)
    usable[:, 0] = False
    usable[0, :4] = False
    assert usable.T.reshape(-1, 4).sum(1).tolist() == [0, 3, 3, 3, 4, 4, 4, 4]
    return usable


def _assert_took_the_same_step(cut: PPO, whole: PPO) -> None:
    after, expected = _parameters(cut), _parameters(whole)
    for name, value in expected.items():
        torch.testing.assert_close(after[name], value, rtol=0.0, atol=2e-6, msg=name)


def _parameters(algo: PPO) -> dict[str, Tensor]:
    return {
        **{f"policy.{name}": p.detach().clone() for name, p in algo.policy.named_parameters()},
        **{
            f"critic.{name}": p.detach().clone() for name, p in algo.critic.graph.named_parameters()
        },
    }


@pytest.mark.parametrize(("micro", "critic_micro"), [(4, 4), (8, None), (None, 2), (16, 16)])
def test_micro_batched_update_takes_the_whole_minibatch_step(
    micro: int | None, critic_micro: int | None
) -> None:
    whole = _ppo(None, None)
    start = _parameters(whole)
    whole_metrics = _update(whole)
    cut = _ppo(micro, critic_micro)
    cut_metrics = _update(cut)

    after, expected = _parameters(cut), _parameters(whole)
    for name, value in expected.items():
        # The update moved every parameter, and the micro-batched one moved it the same way.
        assert not torch.equal(value, start[name]), name
        torch.testing.assert_close(after[name], value, rtol=0.0, atol=2e-6, msg=name)
    assert cut_metrics.keys() == whole_metrics.keys()
    # A mean over rows averages over equal parts exactly. The policy's explained variance is
    # a ratio of variances, which the mean of the parts' ratios only approximates.
    for name in whole_metrics.keys() - {"explained_variance"}:
        assert cut_metrics[name] == pytest.approx(whole_metrics[name], rel=1e-4, abs=1e-5), name


def _reduced_buckets(policy: torch.nn.parallel.DistributedDataParallel) -> list[int]:
    """The gradient buckets the ranks reduce for ``policy`` from here on, one entry per
    reduction, filled by a communication hook that averages as DDP's own reduction does."""
    reduced: list[int] = []

    # Unannotated: DDP holds a hook's annotations against the types themselves, and under
    # this module's postponed evaluation they are strings.
    def counted(group, bucket):
        reduced.append(bucket.index())
        return allreduce_hook(group, bucket)

    policy.register_comm_hook(dist.group.WORLD, counted)
    return reduced


def _check_ranks_take_the_whole_minibatch_step(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        updated = []
        reductions = []
        for micro in (None, 4):
            ctx = DistributedContext(device="cpu", global_rank=rank, world_size=2)
            algo = _ppo(micro, micro, dist_ctx=ctx)
            reduced = _reduced_buckets(algo.policy)
            # Each rank has its own rows, so a part left out of the ranks' average would show.
            _update(algo, data_seed=10 + rank)
            updated.append(_parameters(algo))
            reductions.append(len(reduced))
            algo.close()
        # The ranks average the policy's gradient once a minibatch, whatever it is cut into:
        # every part's backward but the last stays on its rank.
        assert reductions[1] == reductions[0] > 0
        whole, cut = updated
        for name, value in whole.items():
            torch.testing.assert_close(cut[name], value, rtol=0.0, atol=2e-6, msg=name)
            # The ranks took one step between them: every rank holds the same parameters.
            gathered = [torch.zeros_like(value) for _ in range(2)]
            dist.all_gather(gathered, cut[name])
            assert torch.equal(gathered[0], gathered[1]), name
    finally:
        dist.destroy_process_group()


def test_micro_batched_ranks_take_the_whole_minibatch_step(tmp_path: Path) -> None:
    mp.spawn(
        _check_ranks_take_the_whole_minibatch_step,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=2,
        join=True,
    )


def test_micro_batches_take_one_optimizer_step_per_minibatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algo = _ppo(4, 4)
    steps = {"policy": 0, "priv_critic": 0}
    for name, optimizer in (("policy", algo.optimizer), ("priv_critic", algo.critic.optimizer)):
        original = optimizer.step

        def counted(*args, _name: str = name, _step=original, **kwargs):
            steps[_name] += 1
            return _step(*args, **kwargs)

        monkeypatch.setattr(optimizer, "step", counted)

    _update(algo)

    # Two epochs of two minibatches each, whatever the number of micro-batches.
    assert steps == {"policy": 4, "priv_critic": 4}


def test_the_hard_snap_targets_prepass_forwards_a_micro_batch_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = {
        "policy_surrogate": "ppo_with_target",
        "target_tau": 1.0,
        "target_update_freq": 1,
        "surrogate_clip": "standard",
        "target_ratio_clip": 2.0,
    }
    whole = _ppo(None, None, **target)
    _update(whole)
    cut = _ppo(4, None, **target)
    forwarded_rows: list[int] = []
    original = cut._target_log_prob_step

    def counted(inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        forwarded_rows.append(inputs["obs"].shape[0])
        return original(inputs)

    monkeypatch.setattr(cut, "_target_log_prob_step", counted)
    _update(cut)

    # The sweep before the first optimizer step covers the rollout once, four rows a forward:
    # a whole minibatch's forward is what micro-batches exist to avoid.
    assert forwarded_rows == [4] * (ROWS // 4)
    after, expected = _parameters(cut), _parameters(whole)
    for name, value in expected.items():
        torch.testing.assert_close(after[name], value, rtol=0.0, atol=2e-6, msg=name)


def test_exploration_predictor_accumulates_over_the_micro_batches() -> None:
    def predictor(micro: int | None, update: bool) -> dict[str, Tensor]:
        algo = _ppo(micro, None, exploration=make_rnd_cfg(OBS), obs_keys_shapes={"obs": (OBS,)})
        if update:
            _update(algo)
        return {
            name: p.detach().clone() for name, p in algo.exploration.predictor.named_parameters()
        }

    start, whole, cut = predictor(None, False), predictor(None, True), predictor(4, True)
    for name, value in whole.items():
        assert not torch.equal(value, start[name]), name
        torch.testing.assert_close(cut[name], value, rtol=0.0, atol=2e-6, msg=name)


def _aux(normalize: bool) -> dict:
    """The ``_ppo`` arguments of a policy with an auxiliary head and its masked loss."""
    spec = AuxLossConfig(
        prediction_key="pred_object_pos",
        target_key="aux_object_pos",
        loss_type="l2",
        loss_coef=10.0,
        normalize=normalize,
    )
    return {
        "policy": lambda: make_policy_with_aux(OBS, ACTION, hidden_dims=[16], aux_output_dim=AUX),
        "aux_spec": [spec],
    }


@pytest.mark.parametrize("normalize", [False, True])
def test_a_masked_term_averages_over_the_minibatchs_usable_rows(normalize: bool) -> None:
    # One micro-batch holds no usable label and the others three or four: a mean taken within
    # each would weigh three labels as much as four, and the running target statistics would
    # advance once per micro-batch.
    done = ~_ragged_rows()
    whole, cut = _ppo(None, None, **_aux(normalize)), _ppo(4, None, **_aux(normalize))
    whole_metrics = _update(whole, done=done)
    cut_metrics = _update(cut, done=done)

    _assert_took_the_same_step(cut, whole)
    for name in ("aux_loss", "pred_object_pos"):
        assert whole_metrics[name] > 0.0
        assert cut_metrics[name] == pytest.approx(whole_metrics[name], rel=1e-4), name


@pytest.mark.parametrize("micro", [4, 1])
def test_minibatch_scope_advantages_are_normalized_over_the_whole_minibatch(
    micro: int,
) -> None:
    # A micro-batch of one sample has no spread of its own: normalization must use
    # the planned minibatch's moments.
    arguments: dict = {
        "normalization": {
            "obs": {"enabled": True, "clip": 5.0},
            "advantage": {"enabled": True, "scope": "minibatch", "group_by": "pooled"},
        }
    }
    whole, cut = _ppo(None, None, **arguments), _ppo(micro, None, **arguments)
    start = _parameters(whole)
    _update(whole)
    _update(cut)

    for name, value in _parameters(whole).items():
        assert not torch.equal(value, start[name]), name
    _assert_took_the_same_step(cut, whole)


@pytest.mark.parametrize(
    ("update_proportion", "masked"), [(1.0, True), (0.25, False), (0.25, True)]
)
def test_exploration_predictor_averages_over_the_minibatchs_kept_rows(
    monkeypatch: pytest.MonkeyPatch, update_proportion: float, masked: bool
) -> None:
    usable = _ragged_rows()

    def predictor(micro: int | None, update: bool) -> dict[str, Tensor]:
        rnd = {**make_rnd_cfg(OBS), "update_proportion": update_proportion}
        algo = _ppo(micro, None, exploration=rnd, obs_keys_shapes={"obs": (OBS,)})
        if masked:
            # The validity an action chunk's decision endpoints carry, without the chunks.
            monkeypatch.setattr(algo, "exploration_validity", lambda data: usable)
        if update:
            _update(algo)
        return {
            name: p.detach().clone() for name, p in algo.exploration.predictor.named_parameters()
        }

    # The rows a minibatch keeps are drawn once for it and its mean is over the rows kept in
    # all of it, however few of them a micro-batch holds.
    start, whole, cut = predictor(None, False), predictor(None, True), predictor(4, True)
    for name, value in whole.items():
        assert not torch.equal(value, start[name]), name
        torch.testing.assert_close(cut[name], value, rtol=0.0, atol=2e-6, msg=name)


def test_recurrent_micro_batches_are_handed_whole_windows_of_the_minibatch() -> None:
    arguments = {
        "policy": lambda: make_lstm_policy(OBS, ACTION, lstm_units=16, num_envs=ENVS),
        "seq_length": 2,
        # Plain SGD: Adam divides a gradient by its own size, which carries the rounding of an
        # LSTM's near-zero gradients past the tolerance.
        "optimizer": {"type": "torch.optim.SGD", "lr": 1e-2},
        "normalization": {
            "obs": {"enabled": True, "clip": 5.0},
            "advantage": {"enabled": True, "scope": "minibatch"},
        },
        "exploration": {**make_rnd_cfg(OBS), "update_proportion": 0.25},
        "obs_keys_shapes": {"obs": (OBS,)},
    }
    # A sample is a window of two rows: a micro-batch of four rows takes two windows' rows of
    # the minibatch's normalized advantages and of the predictor's kept rows.
    whole, cut = _ppo(None, None, **arguments), _ppo(4, None, **arguments)
    start = _parameters(whole)
    _update(whole)
    _update(cut)

    for name, value in _parameters(whole).items():
        assert not torch.equal(value, start[name]), name
    _assert_took_the_same_step(cut, whole)
    for (name, value), (_, after) in zip(
        whole.exploration.predictor.named_parameters(),
        cut.exploration.predictor.named_parameters(),
        strict=True,
    ):
        torch.testing.assert_close(after, value, rtol=0.0, atol=2e-6, msg=name)


def test_the_decoupled_surrogates_hard_mask_is_refused_with_micro_batches() -> None:
    decoupled = {
        "policy_surrogate": "decoupled",
        "target_tau": 0.99,
        "target_update_freq": 1,
        "surrogate_clip": "standard",
        "behave_weight_threshold": 2.0,
    }
    with pytest.raises(ValueError, match="behave_weight_threshold.*micro_batch_size"):
        _ppo(4, None, **decoupled)
    # The mask alone and micro-batches alone are taken; without the mask the surrogate is a
    # mean over rows.
    unmasked = {**decoupled, "behave_weight_threshold": None}
    _update(_ppo(None, None, **decoupled))
    whole, cut = _ppo(None, None, **unmasked), _ppo(4, None, **unmasked)
    _update(whole)
    _update(cut)
    _assert_took_the_same_step(cut, whole)


def test_chunked_cloning_averages_over_the_minibatchs_valid_controls() -> None:
    torch.manual_seed(51)
    chunk, parts = 4, 2
    policy_cfg = make_policy_cfg(3, 1)
    policy_cfg["graph"]["action_head"]["action_chunk_size"] = chunk
    cfg = {
        "num_envs": 2,
        "device": "cpu",
        "minibatch_size": 4,
        "num_epochs": 1,
        "actor_coef": 0.0,
        "bc_loss_type": "mse",
        "bc_weight": 1.0,
        "optimizer": {"type": "torch.optim.SGD", "lr": 0.01},
    }
    algo = DAgger(ComposedPolicy(policy_cfg, num_envs=2), None, cfg, rollout_horizon=chunk)
    minibatch = {
        "obs": torch.randn(4, 3),
        "action": torch.zeros(4, chunk, 1),
        "teacher_loc": torch.randn(4, chunk, 1),
        "teacher_scale": torch.ones(4, chunk, 1),
        # Two valid controls in the first two rows and six in the last two.
        "action_valid_mask": torch.tensor(
            [
                [True, False, False, False],
                [True, False, False, False],
                [True, True, True, True],
                [True, True, False, False],
            ]
        ),
    }

    def gradient() -> list[Tensor]:
        gradients = [p.grad.clone() for p in algo.policy.parameters() if p.grad is not None]
        algo.policy.zero_grad()
        return gradients

    loss, _ = algo.losses.compute_all(apply_at="policy", **algo.build_policy_context(minibatch))
    loss.backward()
    expected = gradient()
    handed = algo.losses.whole_minibatch("policy", minibatch, slice(None), parts)
    for rows in (slice(0, 2), slice(2, 4)):
        part = {name: column[rows] for name, column in minibatch.items()}
        loss, _ = algo.losses.compute_all(
            apply_at="policy", **algo.build_policy_context({**part, **handed})
        )
        (loss / parts).backward()

    assert any(g.any() for g in expected)
    for actual, value in zip(gradient(), expected, strict=True):
        torch.testing.assert_close(actual, value, rtol=1e-5, atol=1e-7)
    algo.close()


class _CountingLoss(Loss):
    """A term that hands its micro-batches one whole-minibatch entry, under ``key``."""

    def __init__(self, name: str, key: str, apply_at: str = "policy") -> None:
        super().__init__(name, apply_at=apply_at)
        self._key = key

    def compute(self, **kwargs: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        return torch.zeros(()), {}

    def whole_minibatch(
        self, view: Mapping[str, Tensor], idx: Tensor | slice, parts: int
    ) -> dict[str, Tensor]:
        return {self._key: torch.tensor(float(len(self.name)))}


def test_two_terms_handing_one_whole_minibatch_entry_are_refused() -> None:
    count, other = f"{WHOLE_MINIBATCH_PREFIX}count", f"{WHOLE_MINIBATCH_PREFIX}other_count"
    registry = LossRegistry()
    registry.add(_CountingLoss("first", count))
    registry.add(_CountingLoss("second", other))

    handed = registry.whole_minibatch("policy", {}, slice(None), 2)

    assert {key: float(value) for key, value in handed.items()} == {count: 5.0, other: 6.0}
    registry.add(_CountingLoss("third", count))
    with pytest.raises(ValueError, match=f"'third' hands its micro-batches '{count}', already"):
        registry.whole_minibatch("policy", {}, slice(None), 2)
    # A term the schedule does not ask reserves nothing.
    registry["first"].enabled = False
    assert set(registry.whole_minibatch("policy", {}, slice(None), 2)) == {count, other}


def _check_ranks_pool_the_whole_minibatch(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        normalization = {
            "obs": {"enabled": True, "clip": 5.0},
            "advantage": {"enabled": True, "scope": "minibatch", "cross_rank": True},
        }
        # The ranks hold unequal usable rows, so a count left out of the pool would show.
        done = ~_ragged_rows() if rank == 0 else None
        updated = []
        for micro in (None, 4):
            ctx = DistributedContext(device="cpu", global_rank=rank, world_size=2)
            algo = _ppo(micro, None, dist_ctx=ctx, normalization=normalization, **_aux(True))
            _update(algo, data_seed=10 + rank, done=done)
            updated.append(_parameters(algo))
            algo.close()
        whole, cut = updated
        for name, value in whole.items():
            torch.testing.assert_close(cut[name], value, rtol=0.0, atol=2e-6, msg=name)
            gathered = [torch.zeros_like(value) for _ in range(2)]
            dist.all_gather(gathered, cut[name])
            assert torch.equal(gathered[0], gathered[1]), name
    finally:
        dist.destroy_process_group()


def test_micro_batched_ranks_pool_the_whole_minibatchs_counts_and_moments(tmp_path: Path) -> None:
    mp.spawn(
        _check_ranks_pool_the_whole_minibatch,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize(
    ("micro", "minibatch", "message"),
    [
        (5, 16, "does not divide"),
        (0, 16, "positive integer"),
        # 24 of the update's 32 rows leave a last minibatch of 8, which 12 does not cut.
        (12, 24, "leave a last minibatch of 8"),
    ],
)
def test_micro_batches_that_do_not_cut_the_update_are_refused(
    micro: int, minibatch: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ppo(micro, None, minibatch=minibatch)
    with pytest.raises(ValueError, match=message):
        _ppo(None, micro, minibatch=minibatch)


def test_a_shorter_last_minibatch_of_whole_micro_batches_is_taken() -> None:
    check_micro_batches_cut(ROWS, minibatch_samples=24, micro_samples=8, where="algo_cfg")
    whole, cut = _ppo(None, None, minibatch=24), _ppo(8, 8, minibatch=24)
    _update(whole)
    _update(cut)

    for name, value in _parameters(whole).items():
        torch.testing.assert_close(_parameters(cut)[name], value, rtol=0.0, atol=2e-6, msg=name)


def test_micro_batches_need_eager_steps() -> None:
    with pytest.raises(ValueError, match="compile_mode or cuda_graph"):
        _ppo(4, None, compile_mode="default")


def _cuda_amp_ppo(
    micro: int | None,
    critic_micro: int | None,
    *,
    bound_by_constructor: bool,
    amp: bool,
    critic_amp: bool | None,
    amp_dtype: str = "fp16",
) -> PPO:
    """A PPO configured for a CUDA device with autocast, its buffer bound by the constructor or
    after it. No normalizer is built, so nothing moves to the device and it builds without a GPU.
    """
    buffer = SlotBuffer(horizon=HORIZON, slots_per_round=ENVS, device="cpu")
    cfg = {
        "obs_shape": (OBS,),
        "action_shape": (ACTION,),
        "critic_obs_shape": (CRITIC_OBS,),
        "num_envs": ENVS,
        "device": "cuda",
        "amp": amp,
        "amp_dtype": amp_dtype,
        "minibatch_size": 16,
        "micro_batch_size": micro,
        "num_epochs": 2,
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-2},
    }
    critic_cfg = {
        "amp": critic_amp,
        "minibatch_size": 16,
        "micro_batch_size": critic_micro,
        "num_epochs": 2,
        "normalize_input": False,
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-2},
        "obs_specs": {"critic_obs": {"shape": [CRITIC_OBS], "dtype": "float32"}},
    }
    algo = PPO(
        make_policy(OBS, ACTION, hidden_dims=[16]),
        buffer if bound_by_constructor else None,
        cfg,
        critic=make_critic(CRITIC_OBS),
        critic_cfg=critic_cfg,
        rollout_horizon=None if bound_by_constructor else HORIZON,
    )
    if not bound_by_constructor:
        algo.bind_buffer(buffer)
    return algo


@pytest.mark.parametrize("bound_by_constructor", [True, False])
@pytest.mark.parametrize(
    ("micro", "critic_micro", "amp", "critic_amp", "message"),
    [
        (4, None, True, None, r"algo_cfg\.micro_batch_size with algo_cfg\.amp on and "),
        # critic.amp null inherits the algorithm's switch; critic.amp true is the critic's own.
        (None, 4, True, None, r"critic\.micro_batch_size with critic\.amp on and "),
        (None, 4, False, True, r"critic\.micro_batch_size with critic\.amp on and "),
    ],
)
def test_micro_batches_under_an_fp16_scaler_are_refused_on_both_construction_routes(
    bound_by_constructor: bool,
    micro: int | None,
    critic_micro: int | None,
    amp: bool,
    critic_amp: bool | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message + r"algo_cfg\.amp_dtype fp16.*GradScaler"):
        _cuda_amp_ppo(
            micro,
            critic_micro,
            bound_by_constructor=bound_by_constructor,
            amp=amp,
            critic_amp=critic_amp,
        )


@pytest.mark.parametrize("bound_by_constructor", [True, False])
def test_micro_batches_beside_a_step_without_a_scaler_pass_the_bind(
    bound_by_constructor: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The policy's micro-batches accumulate the policy step alone: the critic's fp16 step still
    # takes its whole minibatch in one backward.
    _cuda_amp_ppo(4, None, bound_by_constructor=bound_by_constructor, amp=False, critic_amp=True)
    # bf16 autocast needs no scaler.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    _cuda_amp_ppo(
        4, 4, bound_by_constructor=bound_by_constructor, amp=True, critic_amp=None, amp_dtype="bf16"
    )


class _RowMeanLoss(Loss):
    """A term that is a mean over rows: it defines nothing over the whole minibatch."""

    def compute(self, **kwargs: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        return torch.zeros(()), {}


def _register_on_critics(monkeypatch: pytest.MonkeyPatch, term: Loss) -> None:
    """Every critic built from here on includes ``term`` in its registry at construction."""

    class ExtraLossRegistry(LossRegistry):
        def __init__(self) -> None:
            super().__init__()
            self.add(term)

    monkeypatch.setattr(critic_module, "LossRegistry", ExtraLossRegistry)


@pytest.mark.parametrize("bound_by_constructor", [True, False])
def test_a_critic_term_defined_over_the_whole_minibatch_is_refused_micro_batches(
    bound_by_constructor: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bind(micro: int | None, critic_micro: int | None) -> PPO:
        return _cuda_amp_ppo(
            micro,
            critic_micro,
            bound_by_constructor=bound_by_constructor,
            amp=False,
            critic_amp=None,
        )

    # The critic's schedule hands its micro-batches nothing, so the term's count would be each
    # part's own.
    term = _CountingLoss("count", f"{WHOLE_MINIBATCH_PREFIX}count", apply_at="critic")
    _register_on_critics(monkeypatch, term)
    refusal = (
        r"critic\.micro_batch_size with _CountingLoss 'count' among the critic's loss terms"
        r".*Loss\.whole_minibatch"
    )
    with pytest.raises(ValueError, match=refusal):
        bind(None, 4)
    with pytest.raises(ValueError, match=refusal):
        bind(4, 4)
    # A critic that takes its minibatch whole hands the term its own rows, all of them.
    assert "count" in bind(4, None).critic.losses
    # A term the critic's step does not sum is not weighed at all.
    term.enabled = False
    assert "count" in bind(None, 4).critic.losses
    # A mean over rows is the whole minibatch's from its parts.
    _register_on_critics(monkeypatch, _RowMeanLoss("row_mean", apply_at="critic"))
    assert "row_mean" in bind(None, 4).critic.losses
    # The policy's terms are asked by the policy's schedule, beside a critic cut or not.
    assert _ppo(4, 4, **_aux(True)).losses.whole_minibatch_terms("policy")


def test_a_critic_term_added_before_the_bind_is_refused_micro_batches() -> None:
    algo = PPO(
        make_policy(OBS, ACTION, hidden_dims=[16]),
        None,
        {
            "obs_shape": (OBS,),
            "action_shape": (ACTION,),
            "critic_obs_shape": (CRITIC_OBS,),
            "num_envs": ENVS,
            "device": "cpu",
            "minibatch_size": 16,
            "num_epochs": 2,
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-2},
        },
        critic=make_critic(CRITIC_OBS),
        critic_cfg={
            "minibatch_size": 16,
            "micro_batch_size": 4,
            "num_epochs": 2,
            "normalize_input": False,
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-2},
            "obs_specs": {"critic_obs": {"shape": [CRITIC_OBS], "dtype": "float32"}},
        },
        rollout_horizon=HORIZON,
    )
    algo.critic.losses.add(
        _CountingLoss("count", f"{WHOLE_MINIBATCH_PREFIX}count", apply_at="critic")
    )

    with pytest.raises(ValueError, match="_CountingLoss 'count' among the critic's loss terms"):
        algo.bind_buffer(SlotBuffer(horizon=HORIZON, slots_per_round=ENVS, device="cpu"))


def test_micro_batch_samples_count_whole_sequences() -> None:
    assert micro_batch_samples(None, minibatch_size=48, seq_length=6, where="algo_cfg") is None
    assert micro_batch_samples(12, minibatch_size=48, seq_length=6, where="algo_cfg") == 2
    with pytest.raises(ValueError, match="whole number of the update's 6-row sequences"):
        micro_batch_samples(8, minibatch_size=48, seq_length=6, where="algo_cfg")


def test_split_minibatch_cuts_indices_and_slices_alike() -> None:
    idx = torch.tensor([7, 2, 9, 4, 0, 5])

    assert split_minibatch(idx, None, 10) == [idx]
    parts = split_minibatch(idx, 2, 10)
    assert [part.tolist() for part in parts] == [[7, 2], [9, 4], [0, 5]]
    assert split_minibatch(slice(4, 10), 3, 10) == [slice(4, 7), slice(7, 10)]
    # A slice past the view's end is the shorter last minibatch.
    assert split_minibatch(slice(8, 12), 2, 10) == [slice(8, 10)]
    with pytest.raises(ValueError, match="does not cut into micro-batches of 4"):
        split_minibatch(idx, 4, 10)


def test_merged_metrics_average_over_the_parts_that_report_them() -> None:
    parts = [
        {"loss": torch.tensor(1.0)},
        {"loss": torch.tensor(3.0), "policy_grad_norm": torch.tensor(0.5)},
    ]

    merged = merge_part_metrics(parts)

    assert float(merged["loss"]) == 2.0
    # The gradient norm comes with the last part alone.
    assert float(merged["policy_grad_norm"]) == 0.5
    assert merge_part_metrics(parts[:1]) == parts[0]


def test_a_part_under_an_fp16_scaler_is_refused() -> None:
    algo = _ppo(None, None)
    step: OptimizerStep = algo.policy_opt_step
    step.scaled = True

    with pytest.raises(ValueError, match="enabled GradScaler"):
        step._run_part({}, 0, 2)


def _check_a_warmup_schedule_refuses_micro_batches(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        ctx = DistributedContext(device="cpu", global_rank=rank, world_size=2)
        with pytest.raises(
            ValueError, match="micro_batch_size with a static_graph DDP wrap of 'policy' on 2 ranks"
        ) as refusal:
            _ppo(4, None, dist_ctx=ctx, warmup={"encoder": 1})
        assert "algo_cfg.warmup" in str(refusal.value)
        # The critic's micro-batches are not the policy's: its wrap is not a static graph.
        _ppo(None, 4, dist_ctx=ctx, warmup={"encoder": 1}).close()
    finally:
        dist.destroy_process_group()


def test_micro_batches_beside_a_warmup_schedule_are_refused_on_several_ranks(
    tmp_path: Path,
) -> None:
    # A warm-up schedule wraps the policy with static_graph, whose first backward must
    # synchronize the ranks; a micro-batched minibatch's first backward stays on its rank.
    mp.spawn(
        _check_a_warmup_schedule_refuses_micro_batches,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=2,
        join=True,
    )
    # One rank has no wrapper to trip.
    _ppo(4, None, warmup={"encoder": 1})


def test_a_cohort_growing_past_one_rank_is_refused_micro_batches_beside_a_warmup() -> None:
    # Built on one rank, where nothing is wrapped; the cohort's growth rewraps the policy
    # with static_graph on several, so the membership change is where the refusal falls.
    algo = _ppo(4, None, warmup={"encoder": 1})

    algo.validate_membership_change(1)
    with pytest.raises(
        ValueError, match="micro_batch_size with a static_graph DDP wrap of 'policy' on 2 ranks"
    ):
        algo.validate_membership_change(2)
    # Either alone grows: the critic's micro-batches are not the policy's.
    _ppo(None, 4, warmup={"encoder": 1}).validate_membership_change(2)
    _ppo(4, None).validate_membership_change(2)
