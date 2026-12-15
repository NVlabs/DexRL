import pytest
import torch

from dex_rl.buffers import SlotBuffer
from dex_rl.utils.batch import window_rollout
from dex_rl.utils.returns import compute_gae
from tests.helpers import fill_rounds, read

pytestmark = pytest.mark.replay_buffer


def test_seq_batch_size_interpreted_as_timesteps():
    # T=16, N=4 -> total steps=64. With seq_length=4 -> 16 windows.
    # If minibatch_size=16 timesteps, we expect 4 windows per minibatch,
    # hence 4 minibatches per epoch.
    T, N, S = 16, 4, 4
    buf = SlotBuffer(horizon=T, slots_per_round=N, device="cpu")
    buf.create_tensor("obs", (3,))
    buf.create_tensor("action", (2,))
    buf.create_tensor("log_prob", ())
    buf.create_tensor("value", ())
    buf.create_tensor("reward", ())
    buf.create_tensor("done", (), dtype=torch.bool)

    fill_rounds(buf, 1, lambda: dict(
            obs=torch.randn(N, 3),
            action=torch.randn(N, 2),
            log_prob=torch.randn(N),
            value=torch.randn(N),
            reward=torch.randn(N),
            done=torch.zeros(N, dtype=torch.bool),))
    data = read(buf)
    adv, ret = compute_gae(data["value"], data["reward"],
                           data["done"], torch.zeros(N), torch.zeros(N), 0.99, 0.95)

    seqs, rnn = window_rollout(read(buf), buf.T, buf.N, S, extra={"advantage": adv, "return": ret})
    num_windows = (T // S) * N  # 16
    assert seqs["obs"].shape == (num_windows, S, 3)

    # Manually slice into minibatches of 16 timesteps = 16/S = 4 windows each
    windows_per_batch = 16 // S  # 4
    batches = [
        {k: v[i:i + windows_per_batch] for k, v in seqs.items()}
        for i in range(0, num_windows, windows_per_batch)
    ]
    assert len(batches) == 4, "expected 4 recurrent minibatches for 64 steps / 16 timesteps per batch"
    for b in batches:
        assert b["obs"].shape[0] == 4, "expected 4 windows per minibatch"
        assert b["obs"].shape[1] == S, "expected sequence length on axis 1"
    # No shuffle: first minibatch should start from the first window.
    assert torch.allclose(batches[0]["obs"], read(buf)["obs"].permute(1, 0, 2).reshape(N * (T // S), S, 3)[:4])
