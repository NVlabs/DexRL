"""ComposedPolicy must not double-register its head/encoder aliases.

``_action_head`` / ``_value_head`` / ``_actor_encoder`` / ``_critic_encoder``
are convenience refs to blocks already owned by ``_graph.blocks``. If they
register as a second child path, ``named_parameters()`` emits every weight
twice; for the shared cuDNN LSTM flat-weight storage that breaks CUDA-IPC
aliasing on torch<2.6 (one storage opened per duplicate name → split mapping,
the dextrah-teacher attach crash). Each weight must appear under exactly one
path.
"""
from __future__ import annotations

from fixtures import make_lstm_policy


def test_no_duplicate_parameter_paths():
    p = make_lstm_policy(obs_dim=64, action_dim=23, num_envs=4, lstm_units=256,
                         mlp_units=(512, 512), before_mlp=False,
                         concat_input=True, concat_output=True, layer_norm=False)
    dup = len(list(p.named_parameters(remove_duplicate=False)))
    uniq = len(list(p.named_parameters(remove_duplicate=True)))
    assert dup == uniq, f"aliased duplicate param paths: {dup} vs {uniq} unique"


def test_aliases_usable_but_not_registered():
    p = make_lstm_policy(obs_dim=64, action_dim=23, num_envs=4, lstm_units=256,
                         before_mlp=True, layer_norm=False)
    # Convenience refs still work...
    assert p._action_head is not None
    assert p._actor_encoder is not None
    assert "actor" in p.rnn_components()
    # ...but aren't a second registered module path (block stays owned by _graph).
    modnames = {n for n, _ in p.named_modules()}
    assert "_action_head" not in modnames
    assert "_actor_encoder" not in modnames
    assert any(n.endswith("_graph.blocks.encoder") for n in modnames)
