"""State-action critic ensemble with EMA targets (the twin Q of SAC / TD3).

HAS-A ``num_critics`` independent :class:`BlockGraph`s built from one graph
config, mirroring :class:`~dex_rl.models.critics.critic.Critic`'s
wrapper shape: it owns their optimizer, obs normalizer, DDP wrapping and target
copies, and exposes only what an off-policy update needs. Training forwards go
through ``self.nets`` (DDP-wrapped) so gradient-sync hooks fire; ``self.graphs``
are the bare modules for state / checkpoint / IPC.

Nothing about Q(s, a) needs a new block type — the graph is ordinary wiring: a
fusion block concatenating the critic's observation with ``action``, an encoder,
and a value head writing ``value``::

    graph:
      concat:  {type: ConcatBlock,          inputs: [obs, action],    outputs: [q_in]}
      encoder: {type: MLPEncoderBlock,      inputs: [q_in],           outputs: {embedding: q_emb}}
      q_head:  {type: LinearValueHeadBlock, inputs: {emb: q_emb},     outputs: {value: value}}

``obs_specs`` declares which buffer fields feed it: the policy's own obs keys for
a symmetric critic — which costs no extra storage, since it reads the very rows
the actor does — or a privileged ``critic_obs`` for one that sees more than the actor.

A ``shared_trunk`` block replaces ``obs_specs`` entirely: the algorithm runs the
named policy encoder and puts its embedding on the bus, so the critic graph
starts at the action fusion and owns only the head. See
:class:`~dex_rl.algos.off_policy.config.SharedTrunkConfig`.

A ``trunk`` block (``trunk: {graph: ...}``) is the ensemble's own shared recurrent
prefix: one graph built once, with one Polyak copy, whose outputs every member graph
reads by bus key — the members become feed-forward heads over a common representation.
It is the recurrent-critic layout of Ni et al. (2110.05038) and LSTM-TD3: one recurrence
over the observation history plus one "shortcut" embedding of the current (obs, action),
shared by both Q heads and unrolled once per use instead of once per member. The action
may reach the trunk's feed-forward blocks but never its recurrence, and
``critic_state_init: stored`` is refused (a trunk's state is never collected). A
feed-forward trunk is refused too: sharing two GEMMs was measured a tie with no compute
gain, so the trunk exists for the recurrence alone. See docs/design_record.md, "Ensemble trunk".
"""
import copy
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from dex_rl.algos.off_policy.config import QCriticConfig, SharedTrunkConfig
from dex_rl.core.roles import blocks_writing, one_block
from dex_rl.core.types import VALUE_KEY, TensorSpec
from dex_rl.nn import blocks  # noqa: F401 — trigger block registration
from dex_rl.nn.blocks.value_heads import CategoricalValueHeadBlock
from dex_rl.utils.amp import needs_grad_scaler, restore_grad_scaler_state
from dex_rl.utils.distributed import DistributedConfig, DistributedContext, unwrap_ddp
from dex_rl.utils.lr_scheduler import build_lr_scheduler
from dex_rl.utils.optim import build_optimizer, restore_optimizer_state, soft_update
from dex_rl.utils.running_norm import RunningNormDict
from dex_rl.utils.weight_init import apply_weight_init
from neural_blocks import BlockGraph, BlockGraphConfig
from neural_blocks.core.block import StatefulBlock
from neural_blocks.core.spec import bus_keys

#: Bus key carrying the action the Q value is conditioned on.
ACTION_KEY = "action"


#: What an unroll runs -- a network (the DDP wrapper or the bare graph) or a
#: :class:`_DetachedForward`: a callable from the input bus to the output bus, nothing more.
Forward = Callable[[Dict[str, Tensor]], Dict[str, Tensor]]


class _DetachedForward:
    """A network called with its parameters detached: ``torch.func.functional_call`` over the
    module's own parameters' detached aliases -- the same storage, so the forward reads the live
    weights, but no autograd identity, so a backward through the outputs computes the gradient of
    the *inputs* alone: no weight gradient is produced, accumulated or all-reduced, and no
    activation is saved for one. That is all the actor step needs of the critic (``∂Q/∂a``); the
    critic weight gradient it used to compute went to the next critic step's ``zero_grad``.
    Buffers stay the module's. A :data:`Forward` and nothing more: the unroll takes the module
    that runs beside the bare graph whose state it seeds, so the proxy forwards no attribute -- a
    ``.parameters()`` or an ``isinstance`` on it fails here, not downstream. A call, not a context
    manager: Dynamo inlines ``functional_call`` (trace_rules) and would break the compiled actor
    forward at a ``contextlib`` ``__enter__``.
    """

    def __init__(self, module: nn.Module) -> None:
        self._module = module
        # Built once per proxy, i.e. once per ``policy_q_values`` call, which runs a recurrent
        # graph twice (the burn-in prefix, then the scored window). Not kept across calls: an alias
        # goes stale, silently, when a storage is swapped under its parameter (``Module.to`` keeps
        # the ``Parameter`` and replaces its data), while the traversal costs tens of microseconds
        # eager and is traced once by a compiled or recorded actor step.
        self._detached = {name: p.detach() for name, p in module.named_parameters()}

    def __call__(self, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        return torch.func.functional_call(
            self._module, self._detached, (bus,), tie_weights=True, strict=False)


class QCritic:
    """Ensemble of ``Q(obs…, action)`` critics plus their Polyak targets.

    TODO: this wrapper exists because ``BlockGraph`` cannot express
    an ensemble — each member is a separate graph, the Polyak targets are deep
    copies, :class:`SharedTrunkConfig` hands the actor's trunk across
    explicitly instead of by graph wiring, and the ensemble's own ``trunk`` is a
    second graph read off the raw config with its own Polyak copy, DDP wrapper
    (rewrapped at membership boundaries), checkpoint keys and role in the unroll.
    Once ``BlockGraph`` grows ensemble support, fold all four into ordinary graph
    config; do not copy this pattern elsewhere in the meantime (tracked in
    ``docs/TODO.md``).

    Args:
        cfg:      The ``q_critic:`` config block — ``graph`` and ``obs_specs``
                  are required; the rest is :class:`QCriticConfig`.
        device:   Torch device.
        obs_clip: Clip for the critic-obs normalizer (from the algo's
                  ``normalization.obs.clip``, so actor and critic clip alike).
        dist_ctx: Distributed context; each critic is wrapped independently.
        amp:      Enable autocast for the critic update.
        amp_dtype: Which mixed precision; a GradScaler is built only for
                  fp16, since bf16 does not need one.
    """

    def __init__(
        self,
        cfg: dict,
        *,
        device: str,
        obs_clip: Optional[float] = None,
        dist_ctx: Optional[DistributedContext] = None,
        amp: bool = False,
        amp_dtype: torch.dtype = torch.float16,
    ) -> None:
        if "graph" not in cfg:
            raise ValueError(
                "q_critic config must include a 'graph' declaring the Q network "
                "(fusion of obs + action -> encoder -> value head).")

        # A shared trunk reads the observations on the critic's behalf and hands
        # it an embedding, so the critic declares no obs of its own and runs no
        # normalizer — the actor's has already been applied upstream of it.
        self.shared_trunk: Optional[SharedTrunkConfig] = (
            SharedTrunkConfig.from_dict(cfg["shared_trunk"])
            if cfg.get("shared_trunk") else None)
        if self.shared_trunk is None and "obs_specs" not in cfg:
            raise ValueError(
                "q_critic config must include 'obs_specs' declaring which buffer "
                "fields feed the critic. Example:\n"
                "  obs_specs:\n"
                "    obs: {shape: [42], dtype: float32}")
        if self.shared_trunk is not None and cfg.get("obs_specs"):
            raise ValueError(
                f"q_critic declares both shared_trunk and obs_specs "
                f"{sorted(cfg['obs_specs'])}. A shared trunk reads the actor's "
                f"observations and passes its embedding on, so the critic reads "
                f"none of its own — leave obs_specs empty or drop it.")
        if self.shared_trunk is not None and cfg.get("normalize_input"):
            raise ValueError(
                "q_critic.normalize_input is meaningless under shared_trunk: the "
                "trunk consumes the actor's already-normalized observations, so "
                "a second normalizer would have nothing to normalize.")

        # The ensemble's own shared prefix (module docstring): a mapping holding exactly
        # ``graph``; its optimizer, init and target are the ensemble's. It cannot combine
        # with the actor-side shared trunk — one upstream owner of the critic's obs read.
        trunk_cfg = cfg.get("trunk")
        if trunk_cfg is not None and (not isinstance(trunk_cfg, dict) or set(trunk_cfg) != {"graph"}):
            raise ValueError(
                f"q_critic.trunk must be a mapping with exactly one key, 'graph' (the blocks "
                f"every ensemble member shares); got {trunk_cfg!r}.")
        if trunk_cfg is not None and self.shared_trunk is not None:
            raise ValueError(
                "q_critic declares both shared_trunk (the actor's encoder handed across) and "
                "trunk (the ensemble's own shared prefix); a critic graph has one upstream "
                "owner of its observation read.")

        self._cfg = QCriticConfig.from_dict(cfg)   # from_dict fills an absent weight_init
        if self._cfg.num_critics < 1:
            raise ValueError(
                f"q_critic.num_critics must be >= 1, got {self._cfg.num_critics}")

        self.obs_specs: Dict[str, TensorSpec] = {
            k: TensorSpec(k, tuple(v["shape"]), dtype=v.get("dtype", "float32"))
            for k, v in (cfg.get("obs_specs") or {}).items()
        }
        self.obs_keys: List[str] = list(self.obs_specs.keys())
        if ACTION_KEY in self.obs_specs:
            raise ValueError(
                f"q_critic.obs_specs must not declare {ACTION_KEY!r} — the action "
                f"is put on the bus by the algorithm, not read from obs_specs.")

        self.device = device
        self.dist = dist_ctx or DistributedContext()
        # Env count the recurrent rollout state is eagerly initialized at, set by
        # the algorithm via :meth:`set_rollout_num_envs` before it declares the
        # ``_rnn_qcritic*`` snapshot specs (``critic_state_init: stored`` only).
        self._rollout_num_envs: Optional[int] = None

        graphs = [self._build_graph(cfg["graph"], device, self._cfg.weight_init)
                  for _ in range(self._cfg.num_critics)]
        self.trunk: Optional[BlockGraph] = None
        if trunk_cfg is not None:
            self.trunk = self._build_graph(trunk_cfg["graph"], device, self._cfg.weight_init)
            self._validate_trunk_wiring(self.trunk, graphs[0])
        # "Recurrent" is the algorithm's view: the critic consumes windows (burn-in prefix, zero
        # or stored initial state) and is unrolled, whether the recurrence sits in each member or
        # in the shared trunk. The per-member rollout-state entry points (``rnn_components``,
        # ``advance_rollout_state``, ``reset_rollout_state``, ``stored_rnn_states``) serve
        # ``critic_state_init: stored`` only, and a trunk refuses that mode: its members hold no
        # state, so with a trunk those entry points refuse rather than report an empty state.
        self._is_recurrent = graphs[0].is_recurrent or self.trunk is not None
        if graphs[0].is_recurrent:
            self._validate_recurrent_wiring(graphs[0])

        # Each member's value head is the one block writing ``value``, resolved once here: every
        # read of the value parameterization happens per gradient step, and resolving it there
        # would walk the graph in the hot path. Mirrors how ComposedPolicy caches its heads.
        self._value_heads = [one_block(graph.blocks, VALUE_KEY, owner="q_critic.graph")[1] for graph in graphs]
        self._validate_shared_support()

        # Targets are deep copies taken before the DDP wrap, so they carry the
        # bare module and never join a process group.
        self.targets: List[BlockGraph] = []
        for graph in graphs:
            target = copy.deepcopy(graph)
            target.eval()
            target.requires_grad_(False)
            self.targets.append(target)
        self.target_trunk: Optional[BlockGraph] = None
        self.trunk_net: Optional[nn.Module] = None
        if self.trunk is not None:
            self.target_trunk = copy.deepcopy(self.trunk)
            self.target_trunk.eval()
            self.target_trunk.requires_grad_(False)
            self.trunk_net = self.dist.wrap_for_training(
                self.trunk, DistributedConfig(), name="q_critic_trunk")

        self.nets: List[nn.Module] = [
            self.dist.wrap_for_training(graph, DistributedConfig(), name=f"q_critic_{i}")
            for i, graph in enumerate(graphs)
        ]

        self.obs_normalizer: Optional[RunningNormDict] = None
        if self._cfg.normalize_input:
            self.obs_normalizer = RunningNormDict(
                {k: spec.shape for k, spec in self.obs_specs.items()},
                clip=obs_clip, initial_count=1.0,
            ).to(device)
            # Statistics advance only on freshly collected steps (the algorithm
            # feeds them once per rollout); replayed batches must not move them.
            self.obs_normalizer.eval()

        self.optimizer = build_optimizer(self.parameters(), self._cfg.optimizer)
        self.lr_scheduler = build_lr_scheduler(
            self.optimizer, self._cfg.lr_scheduler,
            dist_ctx=self.dist, num_updates=self._cfg.num_updates)
        self.amp = bool(amp) and "cuda" in str(device)
        self.amp_dtype = amp_dtype
        # Public: the algorithm drives the critic's optimizer step, so it needs
        # the matching scaler (one per optimizer, as AMP requires). bf16 needs
        # none, and not building one is what keeps the step capturable.
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp and needs_grad_scaler(self.amp_dtype))

    def _validate_shared_support(self) -> None:
        """Every ensemble member is built from one config, so a disagreement in
        the value parameterization is a bug rather than a misconfiguration —
        but it would silently produce a target on the wrong support, so it is
        checked rather than assumed."""
        kinds = {type(head) for head in self._value_heads}
        if len(kinds) != 1:
            raise ValueError(
                f"q_critic ensemble members disagree on the value head type: "
                f"{sorted(k.__name__ for k in kinds)}.")
        if not self.is_distributional:
            return
        reference = self._value_heads[0].support
        for index, head in enumerate(self._value_heads[1:], start=1):
            if not torch.equal(head.support, reference):
                raise ValueError(
                    f"q_critic ensemble member {index} carries a different "
                    f"categorical support than member 0.")

    def rewrap_distributed(self) -> None:
        """Replace online reducers, the trunk's with the members'; the algorithm synchronizes
        its target networks."""
        if self.trunk is not None:
            self.trunk_net = self.dist.wrap_for_training(
                self.trunk, DistributedConfig(), name="q_critic_trunk")
        self.nets = [self.dist.wrap_for_training(graph, DistributedConfig(), name=f"q_critic_{i}")
                     for i, graph in enumerate(self.graphs)]

    @property
    def is_distributional(self) -> bool:
        """True when the critics emit logits over a fixed return support."""
        return isinstance(self._value_heads[0], CategoricalValueHeadBlock)

    @property
    def support(self) -> Optional[Tensor]:
        """``(A,)`` atom locations, or ``None`` for a scalar critic."""
        if not self.is_distributional:
            return None
        return self._value_heads[0].support

    def expected_value(self, raw: Tensor) -> Tensor:
        """Collapse a critic output to scalar Q values.

        Identity for a scalar critic. For a distributional one this is
        ``E[Z] = Σ softmax(logits)·support``, which drops the trailing atom axis
        and leaves every downstream consumer — the actor losses, the ensemble
        reduction, the diagnostics — reading the same ``(K, B)`` it always has.
        """
        if not self.is_distributional:
            return raw
        return (torch.softmax(raw, dim=-1) * self.support).sum(dim=-1)

    @staticmethod
    def _validate_recurrent_wiring(graph: BlockGraph) -> None:
        """Require the action to enter *after* the recurrence.

        A recurrent critic's state must summarize the observation history only,
        never the action being evaluated — that is how both recurrent off-policy
        references wire it (the summarizer runs over observations; the action
        joins at the head). It also makes the state independent of which action
        is queried, so a single unroll serves both the stored action of the TD
        loss and the fresh policy action of the actor loss.

        Wire ``obs -> encoder -> concat(emb, action) -> head``, not
        ``concat(obs, action) -> encoder -> head``.
        """
        tainted = {ACTION_KEY}
        for name, block in graph.blocks.items():
            if not (set(bus_keys(block.inputs)) & tainted):
                continue
            if any(isinstance(m, StatefulBlock) for m in block.modules()):
                raise ValueError(
                    f"q_critic graph block {name!r} is recurrent and reads "
                    f"{ACTION_KEY!r} (directly or downstream of it). A recurrent "
                    f"critic must encode the observation history alone and take "
                    f"the action at the head: wire "
                    f"obs -> encoder -> concat(emb, action) -> value_head.")
            tainted |= set(bus_keys(block.outputs))

    @classmethod
    def _validate_trunk_wiring(cls, trunk: BlockGraph, member: BlockGraph) -> None:
        """The trunk is the shared recurrent prefix and the members are its heads. Each rule is a
        refusal: the recurrence belongs to the trunk (a feed-forward trunk shares nothing worth an
        extra Polyak copy, and the members hold no state of their own); no value head in the trunk
        (one Q for every member is not an ensemble); a member does not write a key the trunk
        writes (its tensor would shadow the trunk's on the bus); the member's value path reads,
        from outside the member graph, an output downstream of the trunk's recurrence (else the
        recurrence is dead weight costing an unroll); every trunk block reaches that value path
        (a branch no Q consumes is dead weight, and DDP's unused-parameter error); and the action
        is kept out of the recurrence. Whether Q depends on the action is the algorithm's
        construction-time dQ/da probe, not this check."""
        if not trunk.is_recurrent:
            raise ValueError(
                "q_critic.trunk.graph is feed-forward; the trunk is the ensemble's shared recurrence "
                "(sharing feed-forward layers was measured a tie with no compute gain). Put the "
                "recurrent block in the trunk or drop q_critic.trunk.")
        if member.is_recurrent:
            raise ValueError(
                "q_critic.graph is recurrent while q_critic.trunk is declared; with a trunk the "
                "members are feed-forward heads, so put the recurrent block in q_critic.trunk.graph.")
        stray_heads = blocks_writing(trunk.blocks, VALUE_KEY)
        if stray_heads:
            raise ValueError(
                f"q_critic.trunk.graph block(s) {list(stray_heads)} write {VALUE_KEY!r}; the heads "
                f"belong in q_critic.graph.")
        recurrent = cls._recurrent_outputs(trunk)
        written = {key for block in trunk.blocks.values() for key in bus_keys(block.outputs)}
        member_written = {key for block in member.blocks.values() for key in bus_keys(block.outputs)}
        if member_written & written:
            raise ValueError(
                f"q_critic.graph writes {sorted(member_written & written)}, which q_critic.trunk.graph "
                f"also writes; a member reads the trunk's outputs and must not redefine them (its own "
                f"value would shadow the trunk's on the bus). Rename the member's keys.")
        needed = cls._value_path_inputs(member)
        if not (recurrent & needed):
            raise ValueError(
                f"q_critic.graph's value path reads none of the trunk's recurrent outputs "
                f"{sorted(recurrent)} (the trunk's feed-forward outputs are {sorted(written - recurrent)}; "
                f"the value head reads {sorted(needed)} from outside the member graph). A trunk whose "
                f"recurrence reaches no Q is dead weight costing an unroll, and under DDP its parameters "
                f"are the reducer's unused-parameter error. Wire the value path to an output downstream "
                f"of the trunk's recurrence or drop q_critic.trunk.")
        # The other direction: every trunk block must feed that value path, directly or through
        # another trunk block. Walk back from the keys the member reads.
        reaching = set(needed)
        changed = True
        while changed:
            changed = False
            for block in trunk.blocks.values():
                if set(bus_keys(block.outputs)) & reaching:
                    inputs = set(bus_keys(block.inputs))
                    if not inputs <= reaching:
                        reaching |= inputs
                        changed = True
        for name, block in trunk.blocks.items():
            outputs = set(bus_keys(block.outputs))
            if not (outputs & reaching):
                raise ValueError(
                    f"q_critic.trunk.graph block {name!r} writes {sorted(outputs)} and nothing on the "
                    f"members' value path reads them, directly or through another trunk block; a trunk "
                    f"branch no Q consumes is dead weight (and under DDP the reducer's unused-parameter "
                    f"error). Wire it into the members' value path or remove the block.")
        cls._validate_recurrent_wiring(trunk)

    @staticmethod
    def _recurrent_outputs(trunk: BlockGraph) -> set[str]:
        """The trunk's bus keys that carry its recurrence: written by a stateful block, or by a
        block that reads one of those keys (transitively). The rest of the trunk's outputs are
        feed-forward (``concat(obs, action)``, the shortcut) and prove nothing about the
        recurrence reaching Q."""
        recurrent: set[str] = set()
        changed = True
        while changed:
            changed = False
            for block in trunk.blocks.values():
                outputs = set(bus_keys(block.outputs))
                if outputs <= recurrent:
                    continue
                stateful = any(isinstance(m, StatefulBlock) for m in block.modules())
                if stateful or (set(bus_keys(block.inputs)) & recurrent):
                    recurrent |= outputs
                    changed = True
        return recurrent

    @staticmethod
    def _value_path_inputs(member: BlockGraph) -> set[str]:
        """The bus keys the member's value head reads from outside the member graph: walk from the
        head's inputs through whichever member block writes each key, transitively, and keep the
        leaves no member block writes (observations, the action, a trunk output). Keys produced
        inside the member are not returned -- a member-made key that happens to share a trunk
        output's name is the member's own tensor, not the trunk's."""
        producers = {key: block for block in member.blocks.values() for key in bus_keys(block.outputs)}
        _, head = one_block(member.blocks, VALUE_KEY, owner="q_critic.graph")
        seen: set[str] = set()
        leaves: set[str] = set()
        frontier = list(bus_keys(head.inputs))
        while frontier:
            key = frontier.pop()
            if key in seen:
                continue
            seen.add(key)
            producer = producers.get(key)
            if producer is None:
                leaves.add(key)
            else:
                frontier.extend(bus_keys(producer.inputs))
        return leaves

    @staticmethod
    def _slice_time(bus: Dict[str, Tensor], start: int,
                    stop: Optional[int]) -> Dict[str, Tensor]:
        """Slice every entry of a time-major ``(B, T, ...)`` bus along time."""
        return {key: value[:, start:stop] for key, value in bus.items()}

    @staticmethod
    def _build_graph(graph_cfg: dict, device: str, weight_init: str) -> BlockGraph:
        """Build one critic graph. Called once per ensemble member, so each draws
        its own initialization from the RNG; ``weight_init`` (``q_critic.weight_init``)
        is applied here, before the Polyak target is copied from the member."""
        graph = BlockGraph.from_config(
            BlockGraphConfig.from_dict(graph_cfg, verbose=False)).to(device)
        # rl_games-style zero bias init, matching Policy._zero_biases and
        # Critic.
        for module in graph.modules():
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        apply_weight_init(graph, weight_init)
        return graph

    # ------------------------------------------------------------------
    # Module access
    # ------------------------------------------------------------------

    @property
    def graphs(self) -> List[BlockGraph]:
        """Bare (DDP-unwrapped) critic graphs for state / checkpoint / IPC."""
        return [unwrap_ddp(net) for net in self.nets]

    @property
    def num_critics(self) -> int:
        return self._cfg.num_critics

    def parameters(self) -> Iterator[nn.Parameter]:
        """Every trainable critic parameter: the shared trunk's first, then the
        members' in ensemble order. One optimizer steps them all, so the trunk is
        trained by every member's TD loss."""
        if self.trunk is not None:
            yield from self.trunk.parameters()
        for graph in self.graphs:
            yield from graph.parameters()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @property
    def is_recurrent(self) -> bool:
        """True when the critic is unrolled over windows: the members carry the recurrence, or
        the shared trunk does (whose members then hold no per-member rollout state)."""
        return self._is_recurrent

    def _unroll(self, modules: List[Forward], graphs: List[BlockGraph],
                bus: Dict[str, Tensor], burn_in: int,
                init_states: Optional[List[Tuple[Tensor, ...]]] = None,
                trunk: Optional[Tuple[Forward, BlockGraph]] = None) -> Tensor:
        """Evaluate every ensemble member, stacked on a leading ensemble axis.

        Feed-forward critics are a plain forward. Recurrent ones start each
        member from ``init_states`` — the per-window snapshot the collector took
        under ``critic_state_init: stored`` — or from a zero state when it is
        ``None`` (the default: the critics never ran during rollout, so no state
        was collected for them). Either way the ``burn_in`` prefix then unrolls
        under ``no_grad`` purely to produce a start state, and values are
        returned for the remainder only. That prefix is R2D2's burn-in: it lets
        the *current* weights re-derive a usable state, and keeping it out of the
        autograd graph is the point, both to bound BPTT depth and to keep
        inaccurate early outputs from driving destructive updates.

        A shared ``trunk`` -- the module that runs beside the bare graph whose state
        is seeded, as ``modules`` beside ``graphs``: the DDP wrapper for the online
        pass, the detached proxy for the actor loss, the Polyak copy for the target,
        each with its graph -- is unrolled exactly that way once, from zero, before
        the members; its output bus then replaces the input, and the members read it
        as feed-forward heads with nothing left to burn in.

        A feed-forward critic under a **recurrent actor** still gets a windowed
        bus, because the actor's update is windowed. It has no state to build, so
        the prefix is not burned in — it is simply not scored, which is the only
        thing burn-in means to a network without memory. Dropping those rows here
        rather than at the call site keeps the returned shape identical to the
        recurrent path's, so the loss and the bootstrap gather index the same
        positions whichever critic is configured.
        """
        if trunk is not None:
            if init_states is not None:
                raise ValueError(
                    "init_states was passed to a critic with a shared trunk, whose recurrent "
                    "state is never collected (critic_state_init: stored is refused with "
                    "q_critic.trunk); every window starts it from zero.")
            trunk_module, trunk_graph = trunk
            bus, burn_in = self._unroll_graph(trunk_module, trunk_graph, bus, burn_in, None), 0

        if not graphs[0].is_recurrent:
            if init_states is not None:
                raise ValueError(
                    "init_states was passed but the critic graph is feed-forward; "
                    "there is no recurrent state to seed.")
            scored = self._slice_time(bus, burn_in, None) if burn_in else bus
            return torch.stack([module(scored)[VALUE_KEY] for module in modules])

        values = []
        for i, (module, graph) in enumerate(zip(modules, graphs)):
            init_state = None if init_states is None else init_states[i]
            values.append(self._unroll_graph(module, graph, bus, burn_in, init_state)[VALUE_KEY])
        return torch.stack(values)

    def _unroll_graph(self, module: Forward, graph: BlockGraph, bus: Dict[str, Tensor],
                      burn_in: int, init_state: Optional[Tuple[Tensor, ...]]) -> Dict[str, Tensor]:
        """Unroll one recurrent graph over a ``(B, T, ...)`` window and return its output bus
        for the scored rows: seed the state (the stored snapshot, or zero), burn the prefix in
        under ``no_grad``, then score the remainder with gradients. ``module`` is what runs (the
        DDP wrapper, the bare graph or its detached proxy); ``graph`` is the bare module whose
        state is set."""
        if init_state is None:
            reference = next(graph.parameters())
            graph.init_state(next(iter(bus.values())).shape[0], reference.device, reference.dtype)
        else:
            self._set_graph_flat_state(graph, init_state)
        if burn_in:
            with torch.no_grad():
                self._forward_slice(module, self._slice_time(bus, 0, burn_in))
        return self._forward_slice(module, self._slice_time(bus, burn_in, None))

    @staticmethod
    def _forward_slice(module: Forward, bus: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Run one time slice, keeping the time axis consistent across the graph.

        A recurrent encoder collapses a length-1 time axis — that is its step
        mode, and how it is driven during rollout — but the other bus entries
        keep theirs, so a fusion downstream would see a 2-D embedding beside a
        3-D action. Driving the whole slice in step mode keeps them agreeing,
        and the time axis is restored on the way out.
        """
        step_mode = next(iter(bus.values())).shape[1] == 1
        if step_mode:
            bus = {key: value.squeeze(1) for key, value in bus.items()}
        out = module(bus)
        return {key: value.unsqueeze(1) for key, value in out.items()} if step_mode else out

    def q_values(self, bus: Dict[str, Tensor], *, burn_in: int = 0,
                 init_states: Optional[List[Tuple[Tensor, ...]]] = None) -> Tensor:
        """``(K, B)`` — or ``(K, B, T)`` when recurrent — Q values, grad-enabled.

        ``bus`` carries the critic's obs keys (already normalized) plus
        ``action``. Forwards go through ``self.nets`` so DDP hooks fire.
        ``init_states`` seeds the window unroll from the stored rollout state
        (``critic_state_init: stored``); ``None`` starts from zero.
        """
        trunk = None if self.trunk is None else (self.trunk_net, self.trunk)
        return self._unroll(self.nets, self.graphs, bus, burn_in, init_states, trunk=trunk)

    def policy_q_values(self, bus: Dict[str, Tensor], *, burn_in: int = 0,
                        init_states: Optional[List[Tuple[Tensor, ...]]] = None) -> Tensor:
        """Q values for the **actor** loss, through the bare graphs with their parameters
        detached.

        The actor's gradient only needs ``∂Q/∂a``, but it flows through the
        critic weights on its way there. Routing it through the DDP-wrapped
        ``self.nets`` would arm the critics' reducers a second time inside one
        iteration; the bare graphs keep the critic's gradient sync owned solely
        by its own update. The parameters are detached for the call
        (:class:`_DetachedForward`, which carries the how and the why): the backward
        computes the gradient of the inputs alone, no weight gradient of any member or of
        the shared trunk, and ``∂Q/∂a`` is bitwise what the undetached forward gives
        (``tests/test_q_critic.py``, ``tests/test_q_critic_trunk.py``).
        """
        modules = [_DetachedForward(graph) for graph in self.graphs]
        trunk = None if self.trunk is None else (_DetachedForward(self.trunk), self.trunk)
        return self._unroll(modules, self.graphs, bus, burn_in, init_states, trunk=trunk)

    @torch.no_grad()
    def target_q_values(self, bus: Dict[str, Tensor], *, burn_in: int = 0,
                        init_states: Optional[List[Tuple[Tensor, ...]]] = None) -> Tensor:
        """Q values from the target ensemble (never grad-enabled).

        Under stored seeding the targets start from the **same** online snapshot
        (``init_states``): the two ensembles are Polyak-close, so no separate
        critic state is collected, and the burn-in prefix runs on top of it.
        """
        trunk = None if self.target_trunk is None else (self.target_trunk, self.target_trunk)
        return self._unroll(self.targets, self.targets, bus, burn_in, init_states, trunk=trunk)

    def normalize_obs(self, obs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Apply the critic-obs normalizer without touching its statistics."""
        if self.obs_normalizer is None:
            return obs
        return self.obs_normalizer.normalize(obs)

    def update_obs_stats(self, obs: Dict[str, Tensor]) -> None:
        """Advance the critic-obs statistics over freshly collected steps."""
        if self.obs_normalizer is not None:
            self.obs_normalizer.update(obs)

    # ------------------------------------------------------------------
    # Recurrent rollout state (``critic_state_init: stored``)
    # ------------------------------------------------------------------
    #
    # The critics never act, so nothing collects their recurrent state for free
    # the way the actor's is. ``stored`` opts them in: the critic is run through
    # its graph during collection purely to advance its LSTM (the action joins
    # *after* the recurrence, so the state is a pure function of the observations
    # and the discarded Q value costs nothing), the state is snapshotted at
    # window boundaries alongside the actor's, and each training window seeds
    # from it instead of from zero. Every ensemble member owns an independent
    # graph and LSTM, so each is snapshotted and seeded separately.

    def set_rollout_num_envs(self, n: int) -> None:
        """Env count the rollout-state getters eagerly initialize at.

        The wrapper does not carry ``num_envs`` (unlike a policy), so the
        algorithm hands it over before it reads state shapes to declare the
        ``_rnn_qcritic*`` specs.
        """
        self._rollout_num_envs = int(n)

    def rnn_components(self) -> Dict[str, Callable]:
        """Map ``qcritic{c}`` → its graph's LSTM-state getter, one per member.

        ``{}`` for a feed-forward critic. Mirrors
        :meth:`ComposedPolicy.rnn_components`: the getters lazy-init state so a
        caller can read shapes at construction time, before any forward has run.
        """
        if not self._is_recurrent:
            return {}
        self._refuse_rollout_state_with_trunk("rnn_components")
        return {f"qcritic{c}": self._eager_state_getter(graph)
                for c, graph in enumerate(self.graphs)}

    def _refuse_rollout_state_with_trunk(self, what: str) -> None:
        """The stored-state path snapshots per-member graphs; a trunk's recurrence is
        shared and never collected, so the algorithm refuses ``critic_state_init:
        stored`` with a trunk and these entry points must never be reached."""
        if self.trunk is not None:
            raise ValueError(
                f"QCritic.{what}: a critic with q_critic.trunk has no per-member "
                f"rollout state to store; use critic_state_init: zero.")

    def _eager_state_getter(self, graph: BlockGraph) -> Callable:
        """A getter yielding ``graph``'s flat LSTM state, lazy-initing on first
        call so its shape is readable before the graph has run."""
        def _get() -> Tuple[Tensor, ...]:
            if any(s is None for s in graph.get_state().values()):
                if self._rollout_num_envs is None:
                    raise RuntimeError(
                        "QCritic.set_rollout_num_envs must be called before the "
                        "recurrent critic's rollout state is read.")
                ref = next(graph.parameters())
                graph.init_state(self._rollout_num_envs, ref.device, ref.dtype)
            return self._graph_flat_state(graph)
        return _get

    @staticmethod
    def _graph_flat_state(graph: BlockGraph) -> Tuple[Tensor, ...]:
        """Flatten a graph's per-block state into one tuple of tensors.

        ``graph.get_state()`` is ``{block_key: (h, c)}`` for the single LSTM a
        recurrent critic carries; the snapshot machinery wants a flat
        ``(h, c, …)`` sequence keyed by position.
        """
        flat: List[Tensor] = []
        for block_state in graph.get_state().values():
            flat.extend(block_state)
        return tuple(flat)

    @staticmethod
    def _set_graph_flat_state(graph: BlockGraph,
                              flat: Tuple[Tensor, ...]) -> None:
        """Scatter a flat ``(h, c, …)`` tuple (cuDNN layout) back onto a graph's
        stateful blocks — the inverse of :meth:`_graph_flat_state`.

        Clones each tensor so the unroll's in-place state updates do not reach
        the shared ``init_states`` (one snapshot seeds the online member, its
        Polyak target and the actor-loss pass alike), which would otherwise
        corrupt the seed between those three unrolls.
        """
        current = graph.get_state()
        if any(s is None for s in current.values()):
            ref = flat[0]  # (layers, B, units)
            graph.init_state(ref.shape[1], ref.device, ref.dtype)
            current = graph.get_state()
        state: Dict[str, Any] = {}
        i = 0
        for key, block_state in current.items():
            n = len(block_state)
            state[key] = tuple(t.clone() for t in flat[i:i + n])
            i += n
        graph.set_state(state)

    def advance_rollout_state(self, obs: Dict[str, Tensor],
                              action: Tensor) -> None:
        """Step every critic's recurrent state one rollout tick forward.

        No-op for a feed-forward critic. Runs the full graph in step mode under
        ``no_grad`` (the actor's rollout path) purely for the state side effect —
        the Q value is discarded, since off-policy targets come from the target
        net at learner time, not from a stored behaviour Q. ``obs`` carries at
        least the critic's obs keys (raw; normalized here with the critic's own
        statistics, exactly as the training path does).
        """
        if not self._is_recurrent:
            return
        self._refuse_rollout_state_with_trunk("advance_rollout_state")
        bus = self.normalize_obs({key: obs[key] for key in self.obs_keys})
        bus[ACTION_KEY] = action
        with torch.no_grad():
            for graph in self.graphs:
                graph.predict(bus)

    def reset_rollout_state(self, dones: Tensor) -> None:
        """Zero every critic's recurrent state for finished envs (rollout reset).

        A stored-state entry point like :meth:`advance_rollout_state`: the rollout policy calls
        it only under ``critic_state_init: stored``, which the algorithm refuses with a trunk, so
        a trunk here is a wiring error rather than something to reset (``clear_rollout_state``
        is the trunk's lifecycle hook).
        """
        if not self._is_recurrent:
            return
        self._refuse_rollout_state_with_trunk("reset_rollout_state")
        for graph in self.graphs:
            graph.reset_state(dones)

    def clear_rollout_state(self) -> None:
        """Drop every critic's recurrent state; the next getter re-inits it.

        Used after the construction-time ``dQ/da`` probe, whose forward leaves
        state at the probe batch size — the snapshot ring is sized for
        ``num_envs``, so a stale batch would not fit.
        """
        if not self._is_recurrent:
            return
        if self.trunk is not None:
            self.trunk.clear_state()
            self.target_trunk.clear_state()
        for graph in self.graphs:
            graph.clear_state()

    def stored_rnn_states(
        self, batch: Dict[str, Tensor],
    ) -> Optional[List[Tuple[Tensor, ...]]]:
        """Per-member window-start states from a sampled batch's snapshots.

        Returns one flat ``(h, c, …)`` tuple per ensemble member in cuDNN
        ``(layers, B, units)`` layout, or ``None`` when the batch carries no
        ``_rnn_qcritic*`` fields (feed-forward, or ``critic_state_init: zero``).
        The batch stores them env-major ``(B, layers, units)``; the permute is
        this wrapper's layout concern, matching
        :meth:`ComposedPolicy.load_rnn_state`.
        """
        if not self._is_recurrent:
            return None
        self._refuse_rollout_state_with_trunk("stored_rnn_states")
        states: List[Tuple[Tensor, ...]] = []
        for c in range(self.num_critics):
            loaded: List[Tensor] = []
            i = 0
            while (t := batch.get(f"_rnn_qcritic{c}_{i}")) is not None:
                loaded.append(t.permute(1, 0, 2).contiguous())
                i += 1
            if not loaded:
                return None
            states.append(tuple(loaded))
        return states

    def load_rnn_state(self, batch: Dict[str, Tensor]) -> None:
        """Seed the online critics from a batch's ``_rnn_qcritic*`` snapshots.

        Mirrors :meth:`ComposedPolicy.load_rnn_state`. The ensemble unroll seeds
        online, target and actor-loss passes from one extracted snapshot via
        ``init_states``, so this direct apply is the standalone / single-member
        entry point.
        """
        states = self.stored_rnn_states(batch)
        if states is None:
            return
        for graph, flat in zip(self.graphs, states):
            self._set_graph_flat_state(graph, flat)

    # ------------------------------------------------------------------
    # Targets
    # ------------------------------------------------------------------

    def soft_update_targets(self, tau: float) -> None:
        """Polyak the target ensemble (and the shared trunk's copy) toward the live critics."""
        if self.trunk is not None:
            soft_update(self.target_trunk, self.trunk, tau)
        for target, graph in zip(self.targets, self.graphs):
            soft_update(target, graph, tau)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def state_dict(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {
            f"q{i}": graph.state_dict() for i, graph in enumerate(self.graphs)
        }
        state.update({f"target_q{i}": target.state_dict()
                      for i, target in enumerate(self.targets)})
        if self.trunk is not None:
            state["trunk"] = self.trunk.state_dict()
            state["target_trunk"] = self.target_trunk.state_dict()
        state["optimizer"] = self.optimizer.state_dict()
        if self.scaler.is_enabled():
            state["scaler"] = self.scaler.state_dict()
        if self.lr_scheduler is not None:
            state["lr_scheduler"] = self.lr_scheduler.state_dict()
        if self.obs_normalizer is not None:
            state["obs_normalizer"] = self.obs_normalizer.state_dict()
        return state

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        saved = sum(1 for key in state if key.startswith("q") and key[1:].isdigit())
        if saved != self.num_critics:
            raise ValueError(
                f"checkpoint holds {saved} critic(s) but this ensemble has "
                f"{self.num_critics}; q_critic.num_critics must match the run "
                f"being resumed.")
        if ("trunk" in state) != (self.trunk is not None):
            raise ValueError(
                "checkpoint and ensemble disagree on q_critic.trunk: the checkpoint "
                f"{'holds' if 'trunk' in state else 'has no'} shared-trunk weights and "
                f"this ensemble {'has' if self.trunk is not None else 'declares no'} trunk.")
        for i, graph in enumerate(self.graphs):
            graph.load_state_dict(state[f"q{i}"])
        for i, target in enumerate(self.targets):
            target.load_state_dict(state[f"target_q{i}"])
        if self.trunk is not None:
            self.trunk.load_state_dict(state["trunk"])
            self.target_trunk.load_state_dict(state["target_trunk"])
        restore_optimizer_state(self.optimizer, state["optimizer"])
        if "scaler" in state:
            restore_grad_scaler_state(self.scaler, state["scaler"], checkpoint_key="q_critic.scaler")
        if self.lr_scheduler is not None and "lr_scheduler" in state:
            self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        if self.obs_normalizer is not None and "obs_normalizer" in state:
            self.obs_normalizer.load_state_dict(state["obs_normalizer"])
