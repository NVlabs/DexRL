"""The legacy ``'lr'`` checkpoint restore in PPO and DAgger, and the lr kind they run with.

Neither algorithm captures, so a ``capturable: true`` optimizer keeps a FLOAT lr there (the tensor lr
exists for a captured step only; ``OffPolicy`` converts its two captured optimizers under
``algo_cfg.cuda_graph``). The pre-scheduler ``'lr' in state`` branch writes through ``set_lr`` and the
optimizer restore through ``restore_optimizer_state``, so the group ends at the saved value.
"""
import pytest

from dex_rl.algos.dagger import DAgger
from dex_rl.buffers import SlotBuffer
from tests.fixtures import apply_lr_cfg, make_policy, make_ppo

CAPTURABLE_ADAM = {"type": "torch.optim.Adam", "lr": 3e-4, "capturable": True}


def _legacy_state(algo, saved_lr: float) -> dict:
    """A pre-scheduler checkpoint: no ``lr_scheduler`` block, a float ``lr``."""
    state = algo.checkpoint_state()
    state.pop("lr_scheduler", None)
    state["lr"] = saved_lr
    return state


def _assert_float_lr(optimizer, value: float) -> None:
    for group in optimizer.param_groups:
        assert isinstance(group["lr"], float), "a non-capturing algorithm keeps the float lr"
        assert group["lr"] == pytest.approx(value)


def test_ppo_keeps_a_float_lr_and_the_legacy_restore_lands_the_saved_value():
    algo, _, _ = make_ppo(obs_dim=4, action_dim=2, num_envs=2, horizon=4,
                          optimizer=dict(CAPTURABLE_ADAM))
    _assert_float_lr(algo.optimizer, 3e-4)
    algo.restore_checkpoint(_legacy_state(algo, 5e-4))
    _assert_float_lr(algo.optimizer, 5e-4)
    if algo.lr_scheduler is not None:
        assert algo.lr_scheduler.get_last_lr() == pytest.approx(5e-4)


def test_dagger_keeps_a_float_lr_and_the_legacy_restore_lands_the_saved_value():
    student = make_policy(6, 2, hidden_dims=[16])
    buffer = SlotBuffer(horizon=4, slots_per_round=4, device="cpu")
    cfg = {"obs_shape": (6,), "action_shape": (2,), "num_envs": 4, "device": "cpu",
           "minibatch_size": 16, "num_epochs": 1, "actor_coef": 0.0,
           "optimizer": dict(CAPTURABLE_ADAM)}
    num_updates = apply_lr_cfg(cfg, {})
    algo = DAgger(student, buffer, cfg, num_updates=num_updates)
    _assert_float_lr(algo.optimizer, 3e-4)
    algo.restore_checkpoint(_legacy_state(algo, 5e-4))
    _assert_float_lr(algo.optimizer, 5e-4)
