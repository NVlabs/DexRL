"""PPO with a stereo-RGB actor: the encoder warm-up schedule carried from DAgger, the
rollout-side augmentation through the base RolloutPolicy's obs transform, the on-policy
BatchNorm modes of the ImageEncoderBlock, and the synthetic stereo actor
(tests/stereo_actor_cfg.py)."""
from __future__ import annotations


import pytest
import torch

from dex_rl.algos.ppo import PPO
from dex_rl.buffers.slot_buffer import SlotBuffer
from dex_rl.core.rollout_policy import RolloutPolicy
from dex_rl.utils.distributed import DistributedConfig
from tests.fixtures import make_policy

H, W = 120, 160
STUDENT = {"img_left": (3, H, W), "img_right": (3, H, W), "proprio": (76,), "fabric_states": (69,),
           "last_actions": (23,), "goal_pos": (3,), "goal_quat": (4,), "arm_speed_scale": (1,)}


def _cfg(obs_dim, act_dim, N, T, **extra):
    cfg = {"obs_shape": (obs_dim,), "action_shape": (act_dim,), "num_envs": N, "device": "cpu",
           "minibatch_size": N * T, "num_epochs": 1, "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4}}
    cfg.update(extra)
    return cfg


def test_ppo_warmup_schedule_freezes_then_unfreezes_the_block():
    """algo_cfg.warmup={block: N}: the block is frozen until update N, everything else
    trains from 0 (closed union), static_graph DDP — DAgger's schedule on PPO."""
    obs_dim, act_dim, N, T = 6, 2, 4, 4
    policy = make_policy(obs_dim, act_dim)
    algo = PPO(policy, SlotBuffer(horizon=T, slots_per_round=N, device="cpu"),
               _cfg(obs_dim, act_dim, N, T, warmup={"encoder": 5}))
    assert algo._warmup_schedule == {"encoder": 5}
    dcfg = algo.distributed_config("policy")
    assert dcfg.static_graph and dcfg.trainable_modules is not None
    after = {tm.module: tm.finetune_after for tm in dcfg.trainable_modules}
    enc = algo.policy.blocks["encoder"]
    assert after[enc] == 5 and all(a == 0 for m, a in after.items() if m is not enc)
    assert set(after) == set(algo.policy.blocks.values())                 # closed union: nothing else frozen
    algo._apply_distributed_freeze(algo.policy, dcfg, iter_count=0)
    assert not any(p.requires_grad for p in enc.parameters())
    assert all(p.requires_grad for p in algo.policy.blocks["action_head"].parameters())
    algo._apply_distributed_freeze(algo.policy, dcfg, iter_count=5)
    assert all(p.requires_grad for p in enc.parameters())
    assert algo.distributed_config("priv_critic").trainable_modules is None


def test_ppo_without_warmup_keeps_the_empty_config_and_rejects_unknown_blocks():
    obs_dim, act_dim, N, T = 6, 2, 4, 4
    algo = PPO(make_policy(obs_dim, act_dim), SlotBuffer(horizon=T, slots_per_round=N, device="cpu"),
               _cfg(obs_dim, act_dim, N, T))
    assert algo._warmup_schedule == {}
    dcfg = algo.distributed_config("policy")
    assert isinstance(dcfg, DistributedConfig) and dcfg.trainable_modules is None and not dcfg.static_graph
    with pytest.raises(KeyError, match="stereo_resnet"):                  # fails loud at construction (the wrap)
        PPO(make_policy(obs_dim, act_dim), SlotBuffer(horizon=T, slots_per_round=N, device="cpu"),
            _cfg(obs_dim, act_dim, N, T, warmup={"stereo_resnet": 5000}))


class _Transform:
    def __init__(self):
        self.calls, self.resets = [], []

    def __call__(self, obs, masks=None):
        self.calls.append(masks)
        return {k: (v + 1.0 if k.startswith("img_") else v) for k, v in obs.items()}

    def reset(self, dones):
        self.resets.append(dones.clone())


def test_rollout_policy_obs_transform_hooks():
    """Masks from aux_info feed the transform once and are never buffer keys; images
    are transformed before the policy sees them; reset reaches the transform."""
    policy = make_policy(6, 2)
    tf = _Transform()
    rp = RolloutPolicy(policy=policy, obs_transform=tf)
    assert rp.is_observed_aux_key("mask_left") and rp.is_observed_aux_key("mask_right")
    assert not rp.is_observed_aux_key("object_pos")
    masks = {"mask_left": torch.ones(2, 1, 4, 4), "mask_right": torch.zeros(2, 1, 4, 4)}
    rp.observe_step({"aux_info": {**masks, "object_pos": torch.zeros(2, 3)}})
    out = rp.transform_obs({"img_left": torch.zeros(2, 3, 4, 4), "obs": torch.zeros(2, 6)})
    assert set(tf.calls[0]) == {"mask_left", "mask_right"}                  # object_pos never reaches the transform
    assert float(out["img_left"].mean()) == 1.0 and float(out["obs"].mean()) == 0.0
    rp.transform_obs({"img_left": torch.zeros(2, 3, 4, 4)})
    assert tf.calls[1] is None                                               # masks are single-use
    rp.observe_step(None)
    assert rp._last_masks is None
    rp.reset(torch.tensor([True, False]))
    assert len(tf.resets) == 1
    plain = RolloutPolicy(policy=make_policy(6, 2))                          # no transform: identity
    obs = {"obs": torch.randn(2, 6)}
    assert plain.transform_obs(obs) is obs


def test_ppo_rollout_assembly_wires_the_transform_only_with_vision_keys():
    from dex_rl.algos.ppo import assembly as A
    import inspect
    src = inspect.getsource(A.assemble_ppo_rollout_policy)
    assert "obs_transform=obs_transform" in src and "vision_obs_keys" in src and "exp.embedding" in src


def test_stereo_actor_builds_the_frozen_backbone_the_recurrent_critic_and_rnd():
    """The default fixture builds a frozen backbone fused with the state inputs, a recurrent critic with a linear
    value head over critic_obs, and its RND exploration block over the curiosity field."""
    from dex_rl.algos.exploration import RND, build_exploration_module
    from dex_rl.config import TrainingRunConfig
    from dex_rl.models.factory import build_critic, build_policy
    from dex_rl.utils.env import EnvInfo
    from tests.stereo_actor_cfg import OBS_KEYS, stereo_ppo_raw
    exp = TrainingRunConfig.from_yaml(stereo_ppo_raw())
    keys = list(OBS_KEYS)
    assert exp.obs_groups["obs"] == keys and exp.obs_groups["states"] == ["critic"]
    exp.set_env_info(EnvInfo(obs_dim=176, action_dim=23, critic_obs_dim=443,
                             obs_groups={"obs": keys, "states": ["critic"], "curiosity": ["curiosity"]},
                             obs_space_shapes={**STUDENT, "critic": (443,), "curiosity": (51,)}))
    exp.resolve_env_info()
    exp.policy["graph"]["stereo_resnet"]["pretrained"] = False           # no download in the test
    N = 2                                                                # NOT exp.num_envs: two 3x120x160 images per env
    policy = build_policy(exp.policy, num_envs=N, device="cpu")
    assert list(policy.obs_keys) == keys
    enc = policy.blocks["stereo_resnet"]
    assert enc.is_frozen and not any(p.requires_grad for p in enc.parameters())
    bus = policy.predict({k: torch.rand(N, *s) for k, s in STUDENT.items()})
    assert tuple(bus["action"].shape) == (N, 23) and tuple(bus["value"].shape) == (N,)
    assert tuple(bus["stereo_emb"].shape) == (N, 64) and tuple(bus["state_obs_flat"].shape) == (N, 176)
    assert tuple(bus["obs_concat"].shape) == (N, 240) and tuple(bus["pred_object_pos"].shape) == (N, 3)
    assert exp.algo_cfg["vision_obs_keys"] == ["img_left", "img_right"]
    assert exp.embedding and set(exp.embedding["augmentation"]) == {"color", "motion_blur", "background"}
    assert exp.policy["requires_cameras"] is True
    critic = build_critic(exp.critic, critic_obs_dim=443, num_envs=N, device="cpu")
    assert list(critic.blocks) == ["encoder", "value_head"]
    assert tuple(critic.predict({"critic_obs": torch.rand(N, 443)})["value"].shape) == (N,)
    rnd = build_exploration_module(exp.algo_cfg["exploration"], algo_cfg=exp.algo_cfg, num_envs=N, gamma=exp.algo_cfg["gamma"],
                                   device="cpu")
    assert isinstance(rnd, RND) and rnd.resolved_cfg["predictor_graph"]["embed"]["input_dim"] == 51


def _encoder(**kw):
    from dex_rl.nn.blocks import ImageEncoderBlock, ImageEncoderConfig
    kw.setdefault("bn_running_stats", "update")
    kw.setdefault("embed_dim", 32)
    blk = ImageEncoderBlock(ImageEncoderConfig(inputs=["img_left", "img_right"], outputs=["l", "r"],
                                               model="resnet18", pretrained=False, **kw))
    blk._init_weights()                                                   # the factory's post-construction hook applies freeze
    return blk


def test_follow_freeze_runs_batchnorm_in_eval_while_frozen_and_the_default_follows_the_module():
    """bn_running_stats: follow_freeze = a frozen ImageEncoderBlock is the same function in the
    rollout and in the learner minibatch: eval-mode BatchNorm (running stats), no running-stat
    mutation, identical outputs for different batch compositions; unfreezing restores the module's
    mode. The preset default (update) follows the enclosing module's mode even while frozen."""
    blk = _encoder(freeze=True, bn_running_stats="follow_freeze")
    assert blk.is_frozen and not blk._encoder.training and blk.training   # block in train mode, backbone in eval
    blk.train()                                                           # the enclosing policy's mode flips must not re-enable BN training
    assert not blk._encoder.training
    bn = next(m for m in blk._encoder.modules() if isinstance(m, torch.nn.BatchNorm2d))
    rm = bn.running_mean.clone()
    x = torch.rand(6, 3, 64, 64)
    out_big = blk.forward({"img_left": x, "img_right": x})["l"]
    out_small = blk.forward({"img_left": x[:2], "img_right": x[:2]})["l"]
    assert torch.equal(bn.running_mean, rm)                               # no stat mutation from a frozen backbone
    assert torch.allclose(out_big[:2], out_small, atol=1e-5)              # batch composition does not change the function
    blk.unfreeze()
    assert blk._encoder.training and not blk.is_frozen
    blk.eval(); assert not blk._encoder.training
    plain = _encoder()
    assert plain._encoder.training                                        # unfrozen default unchanged (DAgger fine-tune path)
    # the framework's freeze pass flips requires_grad directly (no unfreeze() call); a
    # train(mode) re-sync afterwards restores the backbone's mode
    blk.train()                                                           # policy in train mode again
    for p in blk.parameters():
        p.requires_grad = False
    blk.train(blk.training); assert not blk._encoder.training              # frozen by the pass -> eval
    for p in blk.parameters():
        p.requires_grad = True
    blk.train(blk.training); assert blk._encoder.training                  # unfrozen by the pass -> the policy's mode
    shipped = _encoder(freeze=True)                                       # the preset default: update
    assert shipped.is_frozen and shipped._encoder.training                # a frozen block still follows the module's mode
    shipped.eval(); assert not shipped._encoder.training


def test_ppo_warmup_freeze_pass_resyncs_the_frozen_encoder_mode():
    """algo_cfg.warmup on a stereo policy: the encoder's BatchNorm is in eval while the
    freeze pass holds it frozen and returns to train mode when the schedule unfreezes it
    (the requires_grad path, not block.unfreeze())."""
    from dex_rl.models.factory import build_policy
    from dex_rl.nn.blocks import ImageEncoderBlock
    policy_cfg = {
        "obs_specs": {"obs": {"shape": [8], "dtype": "float32"},
                      "img_left": {"shape": [3, 32, 32], "dtype": "float32"}, "img_right": {"shape": [3, 32, 32], "dtype": "float32"}},
        "graph": {
            "encoder": {"type": "ImageEncoderBlock", "inputs": ["img_left", "img_right"], "outputs": ["left_tokens", "right_tokens"],
                        "model": "resnet18", "bn_running_stats": "follow_freeze", "embed_dim": 16, "pretrained": False, "freeze": True},
            "fusion": {"type": "MultiviewFusionBlock", "inputs": ["left_tokens", "right_tokens"],
                       "outputs": {"embedding": "stereo_emb"}, "embed_dim": 16, "n_heads": 2, "n_blocks": 1, "output_dim": 8, "dropout": 0.0},
            "concat": {"type": "ConcatBlock", "inputs": ["obs", "stereo_emb"], "outputs": ["x"]},
            "mlp": {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None, "inputs": ["x"], "outputs": {"embedding": "emb"}, "input_dim": 16, "hidden_dims": [16], "activation": "elu"},
            "action_head": {"type": "GaussianActionHeadBlock", "sampling_mode": "icdf", "inputs": {"emb": "emb", "action": "action"},
                            "outputs": {"loc": "loc", "scale": "scale", "log_prob": "log_prob", "entropy": "entropy"},
                            "predict_inputs": {"emb": "emb"},
                            "predict_outputs": {"loc": "loc", "scale": "scale", "action": "action", "log_prob": "log_prob", "entropy": "entropy"},
                            "input_dim": 16, "action_dim": 2, "log_std_init": 0.0, "mean_activation": "none", "sigma_mode": "free",
                            "log_std_bounds": [float("-inf"), float("inf")]},
            "value_head": {"type": "LinearValueHeadBlock", "inputs": {"emb": "emb"}, "outputs": {"value": "value"}, "input_dim": 16},
        },
    }
    N, T = 2, 4
    policy = build_policy(policy_cfg, num_envs=N, device="cpu")
    algo = PPO(policy, SlotBuffer(horizon=T, slots_per_round=N, device="cpu"),
               _cfg(8, 2, N, T, warmup={"encoder": 3}))
    enc = next(b for b in algo.policy.blocks.values() if isinstance(b, ImageEncoderBlock))
    assert enc.is_frozen and not enc._encoder.training                    # construction-time wrap at update 0
    dcfg = algo.distributed_config("policy")
    algo._apply_distributed_freeze(algo.policy, dcfg, iter_count=3)       # the schedule fires
    assert not enc.is_frozen and enc._encoder.training                    # BatchNorm back to the policy's (train) mode
    algo._apply_distributed_freeze(algo.policy, dcfg, iter_count=0)
    assert enc.is_frozen and not enc._encoder.training


def test_multiview_fusion_dropout_zero_is_deterministic():
    from dex_rl.nn.blocks import MultiviewFusionBlock, MultiviewFusionConfig
    mk = lambda d: MultiviewFusionBlock(MultiviewFusionConfig(inputs=["l", "r"], outputs={"embedding": "e"},
                                                              embed_dim=16, n_heads=2, n_blocks=1, output_dim=8, tokens_per_view=4, dropout=d))
    l, r = torch.randn(3, 4, 16), torch.randn(3, 4, 16)
    det = mk(0.0); det.train()
    assert torch.equal(det.forward({"l": l, "r": r})["e"], det.forward({"l": l, "r": r})["e"])
    assert MultiviewFusionConfig(inputs=[], outputs={}, embed_dim=16, n_heads=2, n_blocks=1, output_dim=8).dropout == 0.1   # DAgger default unchanged


def test_concat_detach_inputs_stops_the_gradient_on_the_named_branch():
    """The aux path's stop-gradient: detached inputs carry no gradient, the others do. A name
    outside ``inputs`` is a wiring error the block refuses when it is built, not at its first
    forward."""
    from dex_rl.nn.blocks import ConcatBlock, ConcatBlockConfig
    blk = ConcatBlock(ConcatBlockConfig(inputs=["emb", "state", "stereo"], outputs=["out"], detach_inputs=("emb",)))
    emb, state, stereo = (torch.randn(3, 4, requires_grad=True) for _ in range(3))
    out = blk.forward({"emb": emb, "state": state, "stereo": stereo})["out"]
    assert tuple(out.shape) == (3, 12) and torch.equal(out[:, :4], emb.detach())
    out.sum().backward()
    assert emb.grad is None and state.grad is not None and stereo.grad is not None
    plain = ConcatBlock(ConcatBlockConfig(inputs=["a", "b"], outputs=["out"]))
    a, b = torch.randn(2, 3, requires_grad=True), torch.randn(2, 3, requires_grad=True)
    plain.forward({"a": a, "b": b})["out"].sum().backward()
    assert a.grad is not None and b.grad is not None                       # default unchanged
    with pytest.raises(ValueError, match=r"detach_inputs \['zzz'\] not among inputs \['a', 'b'\]"):
        ConcatBlock(ConcatBlockConfig(inputs=["a", "b"], outputs=["out"], detach_inputs=("zzz",)))


def _vision_policy_cfg() -> dict:
    """A one-image policy: a mono CNN over ``img`` concatenated with ``obs``."""
    return {
        "obs_specs": {"obs": {"shape": [4], "dtype": "float32"}, "img": {"shape": [3, 64, 64], "dtype": "float32"}},
        "graph": {
            "cnn": {"type": "MonoCNNEncoderBlock", "inputs": ["img"], "outputs": {"embedding": "img_emb"},
                    "in_channels": 3, "input_height": 64, "input_width": 64, "output_dim": 8},
            "concat": {"type": "ConcatBlock", "inputs": ["obs", "img_emb"], "outputs": ["x"]},
            "mlp": {"type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None, "inputs": ["x"],
                    "outputs": {"embedding": "emb"}, "input_dim": 12, "hidden_dims": [8], "activation": "elu"},
            "action_head": {"type": "GaussianActionHeadBlock", "sampling_mode": "icdf", "inputs": {"emb": "emb", "action": "action"},
                            "outputs": {"loc": "loc", "scale": "scale", "log_prob": "log_prob", "entropy": "entropy"},
                            "predict_inputs": {"emb": "emb"},
                            "predict_outputs": {"loc": "loc", "scale": "scale", "action": "action", "log_prob": "log_prob", "entropy": "entropy"},
                            "input_dim": 8, "action_dim": 2, "log_std_init": 0.0, "mean_activation": "none", "sigma_mode": "free",
                            "log_std_bounds": [float("-inf"), float("inf")]},
            "value_head": {"type": "LinearValueHeadBlock", "inputs": {"emb": "emb"}, "outputs": {"value": "value"}, "input_dim": 8},
        },
    }


def _vision_ppo(num_envs: int = 2, horizon: int = 2):
    """A PPO over a one-image policy, unbound."""
    from dex_rl.models.factory import build_policy
    policy = build_policy(_vision_policy_cfg(), num_envs=num_envs, device="cpu")
    cfg = _cfg(4, 2, num_envs, horizon, vision_obs_keys=["img"])
    return PPO(policy, None, cfg, rollout_horizon=horizon)


def test_ppo_rollout_assembly_acts_on_the_augmented_frames():
    """Through assemble_ppo_rollout_policy: the assembled RolloutPolicy carries the vision transform and acts
    on its output; with no augmentation part enabled that is the raw frame, which the env keeps."""
    from types import SimpleNamespace

    from dex_rl.algos.ppo.assembly import assemble_ppo_rollout_policy
    off = {"enabled": False}
    exp = SimpleNamespace(
        env_info=SimpleNamespace(critic_obs_dim=0, extras={}, obs_space_shapes={"obs": (4,), "img": (3, 64, 64)}),
        device="cpu", num_envs=2, rollout_horizon=16, policy=_vision_policy_cfg(), critic=None,
        algo_cfg={"vision_obs_keys": ["img"]},
        embedding={"augmentation": {"color": off, "motion_blur": off, "background": off}})
    rollout_policy = assemble_ppo_rollout_policy(exp=exp)
    assert type(rollout_policy) is RolloutPolicy and rollout_policy._obs_transform is not None
    img = torch.rand(2, 3, 64, 64)
    raw = {"obs": torch.randn(2, 4), "img": img.clone()}
    rollout_policy.act(raw)
    assert torch.equal(rollout_policy.last_obs["img"], img)
    assert torch.equal(raw["img"], img)                                   # the env's frame is left alone


def test_ppo_refuses_unknown_image_keys():
    from tests.fixtures import make_policy
    policy = make_policy(4, 2)
    with pytest.raises(ValueError, match="does not observe"):
        PPO(policy, None, _cfg(4, 2, 2, 2, vision_obs_keys=["img"]), rollout_horizon=2)


def test_multiview_fusion_fused_attention_matches_the_weighted_path_and_uses_no_weight_maps():
    """need_weights=False in the fusion's cross-attention: same function (close to float error),
    no materialized (B, heads, tokens, tokens) weight maps in the backward."""
    import inspect
    import dex_rl.nn.blocks.fusion.multiview as SF
    from dex_rl.nn.blocks.fusion.multiview import _MultiviewTransformer
    assert "need_weights=False" in inspect.getsource(SF._CrossAttentionBlock.forward)
    torch.manual_seed(0)
    m = _MultiviewTransformer(embed_dim=32, n_heads=4, n_blocks=2, num_views=2, tokens_per_view=8, dropout=0.0).eval()
    x = torch.randn(5, 16, 32)
    out = m(x)
    # reference: the pre-change path (weights requested), same parameters
    def ref_forward(self, h_in, attn_mask=None):
        h = self.norm1(h_in); h, w = self.attn(h, h, h, attn_mask=attn_mask, need_weights=True)
        assert w is not None
        h_in = h_in + h
        return h_in + self.ffn(self.norm2(h_in))
    orig = SF._CrossAttentionBlock.forward
    SF._CrossAttentionBlock.forward = ref_forward
    try:
        ref = m(x)
    finally:
        SF._CrossAttentionBlock.forward = orig
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4)


class _ImgEnv:
    """A one-image env: float frames in [0, 1] plus a value just outside it. Every frame it emits is
    kept, so a test can hold the stored rows against the acted-on frames."""
    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.frames: list[torch.Tensor] = []

    def _obs(self):
        img = torch.rand(self.num_envs, 3, 64, 64)
        img[:, 0, 0, 0] = 1.2
        self.frames.append(img.clone())
        return {"obs": torch.randn(self.num_envs, 4), "img": img}

    def reset(self):
        return self._obs(), {}

    def step(self, action):
        n = self.num_envs
        return self._obs(), torch.zeros(n), torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool), {}

    def close(self):
        pass


def _collect_one_rollout():
    """One two-step rollout of a vision PPO over _ImgEnv with ``terminal_img`` declared (the way an
    exploration module declares its boundary frame): the buffer, the env (its emitted frames) and
    the rollout policy, a RolloutPolicy with a no-augmentation vision transform."""
    from dataclasses import replace

    from dex_rl.collectors.local import LocalCollector
    from dex_rl.utils.image_augmentation import VisionObsTransform
    algo = _vision_ppo(num_envs=2, horizon=2)
    buf = SlotBuffer(horizon=2, slots_per_round=2, device="cpu")
    algo.bind_buffer(buf)
    img_spec = next(s for s in algo.tensor_specs() if s.name == "img")
    buf.create_from_specs([replace(img_spec, name="terminal_img", per_timestep=False)])
    algo.rollout_policy = RolloutPolicy(policy=algo.policy, critic=None,
                                        obs_transform=VisionObsTransform(None, ["img"]))
    env = _ImgEnv(2)
    collector = LocalCollector(env, policy=algo.rollout_policy, buffer=buf, rollout_horizon=2, num_envs=2)
    next(iter(collector))                                   # 2 steps + the boundary frame
    assert len(env.frames) == 3                             # reset, after step 1 (acted on), after step 2 (boundary)
    return buf, env, algo.rollout_policy


def test_local_collector_stores_the_image_fields_unchanged():
    """Rows and the boundary frame hold the raw frames bit for bit (the 1.2 outside [0, 1] included;
    nothing quantizes or clamps), and the bootstrap consumed the stored boundary frame."""
    buf, env, rollout_policy = _collect_one_rollout()
    rows = buf.peek().data["img"]                           # (T, N, 3, 64, 64)
    assert rows.dtype == torch.float32 and rows.shape[:2] == (2, 2)
    for t in range(2):
        assert torch.equal(rows[t], env.frames[t])
    boundary = buf.get_batch_tensor("terminal_img")
    assert torch.equal(boundary, env.frames[2])
    assert torch.equal(rollout_policy.last_obs["img"], boundary)
