"""A container finds its value head by the bus key the head declares (``dex_rl.core.roles``),
never by scanning the graph for a class: the one block writing ``value`` is the value head of
the critic, the policy and every Q ensemble member, and the question asked of it afterwards
(a return distribution?) is a type question of that resolved block. Pins the helper's outcomes, each container's adoption, a source guard against
a re-introduced class scan, and that every shipped graph resolves to the block the class scan
found."""
import ast
import pathlib

import pytest

import dex_rl.algos.ppo.algo as ppo_algo
import dex_rl.core
import dex_rl.core.algorithm as core_algorithm
import dex_rl.models.critics.critic as pc
import dex_rl.models.critics.q_critic as q_critic_module
import dex_rl.models.policies.composed as composed
import dex_rl.utils.checkpoint as checkpoint_module
from dex_rl.core.roles import blocks_writing, one_block
from dex_rl.core.types import VALUE_KEY
from dex_rl.models.build import build_critic_from_config
from dex_rl.models.critics.q_critic import QCritic
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.nn.blocks.value_heads import (
    LinearValueHeadBlock,
    LinearValueHeadConfig,
    ValueHeadBlock,
)
from neural_blocks import BlockGraph
from neural_blocks.factory import build_block_from_dict
from neural_blocks.utils.yaml_load import load_yaml
from tests.fixtures import make_critic_cfg, make_policy_cfg, make_q_critic_cfg
from tests.test_q_critic_trunk import _cfg as _trunk_critic_cfg

CONFIGS = pathlib.Path(__file__).resolve().parent.parent / "configs"


def _linear_head(writes: str = VALUE_KEY) -> LinearValueHeadBlock:
    return LinearValueHeadBlock(LinearValueHeadConfig(
        inputs={"emb": "emb"}, outputs={"value": writes}, input_dim=4))


def _encoder_writing(key: str):
    """An MLP encoder whose embedding lands under ``key``: a writer of the key that is no value head."""
    return build_block_from_dict({
        "type": "MLPEncoderBlock", "interlayer_norm": False, "first_activation": None,
        "inputs": ["obs"], "outputs": {"embedding": key}, "input_dim": 4, "hidden_dims": [4],
        "activation": "elu"})


# ── the helper ───────────────────────────────────────────────────────────

def test_one_block_returns_the_one_declared_writer_by_name():
    graph = BlockGraph({"aux": _linear_head("aux_value"), "value_head": _linear_head()})
    assert blocks_writing(graph.blocks, VALUE_KEY) == {"value_head": graph.blocks["value_head"]}
    name, block = one_block(graph.blocks, VALUE_KEY, owner="x")
    assert name == "value_head" and block is graph.blocks["value_head"]


def test_one_block_reads_declarations_not_classes():
    """A value head writing another key is not THE value head; an encoder writing ``value`` is."""
    blocks = {"enc": _encoder_writing(VALUE_KEY), "aux": _linear_head("aux_value")}
    name, block = one_block(blocks, VALUE_KEY, owner="x")
    assert name == "enc" and block is blocks["enc"] and not isinstance(block, ValueHeadBlock)


def test_one_block_refuses_no_writer_naming_owner_key_and_blocks():
    blocks = {"enc": _encoder_writing("emb"), "aux": _linear_head("aux_value")}
    with pytest.raises(ValueError, match=r"^x: no block writes 'value' \(blocks: \['enc', 'aux'\]\); exactly one must$"):
        one_block(blocks, VALUE_KEY, owner="x")
    assert one_block(blocks, VALUE_KEY, owner="x", optional=True) is None


def test_one_block_refuses_two_writers_naming_both_optional_or_not():
    blocks = {"enc": _encoder_writing("emb"), "value_head": _linear_head(), "value_head_2": _linear_head()}
    both = r"^x: 2 blocks write 'value' \(\['value_head', 'value_head_2'\]\); exactly one must, each later one would overwrite"
    with pytest.raises(ValueError, match=both):
        one_block(blocks, VALUE_KEY, owner="x")
    with pytest.raises(ValueError, match=both):
        one_block(blocks, VALUE_KEY, owner="x", optional=True)


# ── the state-value critic ───────────────────────────────────────────────

def test_critic_with_two_value_heads_is_refused_by_name_at_construction():
    cfg = make_critic_cfg(8)
    cfg["graph"]["value_head_2"] = dict(cfg["graph"]["value_head"])
    graph = build_critic_from_config(cfg, critic_obs_dim=8, num_envs=1, device="cpu")
    with pytest.raises(ValueError, match=r"privileged_critic: 2 blocks write 'value' \(\['value_head', 'value_head_2'\]\)"):
        pc.Critic(graph, cfg, device="cpu", num_envs=1)


# ── the policy ───────────────────────────────────────────────────────────

def test_composed_policy_refuses_two_value_heads_by_name():
    cfg = make_policy_cfg(4, 2)
    cfg["graph"]["value_head_2"] = dict(cfg["graph"]["value_head"])
    with pytest.raises(ValueError, match=r"ComposedPolicy: 2 blocks write 'value' \(\['value_head', 'value_head_2'\]\)"):
        ComposedPolicy(cfg, num_envs=1)


# ── the Q ensemble ───────────────────────────────────────────────────────

def test_q_critic_members_refuse_zero_or_two_value_writers_by_name():
    two = make_q_critic_cfg(6, 3)
    two["graph"]["q_head_2"] = dict(two["graph"]["q_head"])
    with pytest.raises(ValueError, match=r"q_critic.graph: 2 blocks write 'value' \(\['q_head', 'q_head_2'\]\)"):
        QCritic(two, device="cpu")
    none = make_q_critic_cfg(6, 3)
    del none["graph"]["q_head"]
    with pytest.raises(ValueError, match=r"q_critic.graph: no block writes 'value' \(blocks: \['concat', 'encoder'\]\)"):
        QCritic(none, device="cpu")


def test_q_critic_member_beside_a_trunk_is_resolved_by_the_same_rule():
    cfg = _trunk_critic_cfg()
    cfg["graph"]["q_head_2"] = dict(cfg["graph"]["q_head"])
    with pytest.raises(ValueError, match=r"q_critic.graph: 2 blocks write 'value' \(\['q_head', 'q_head_2'\]\)"):
        QCritic(cfg, device="cpu")


def test_q_critic_distributional_is_a_type_question_of_the_resolved_head():
    assert QCritic(make_q_critic_cfg(6, 3, num_atoms=11), device="cpu").is_distributional
    assert not QCritic(make_q_critic_cfg(6, 3), device="cpu").is_distributional


# ── the guard: no container scans the graph for a value-head class ──────

ROLE_SITES = (pc, composed, q_critic_module, ppo_algo, core_algorithm, checkpoint_module)


def _loop_targets(target: ast.expr) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_loop_targets(t) for t in target.elts))
    return set()


def _is_blocks_mapping(node: ast.expr) -> bool:
    """The ``blocks`` mapping itself: ``<x>.blocks``, or the bare name ``blocks`` when it is passed in."""
    return ((isinstance(node, ast.Name) and node.id == "blocks")
            or (isinstance(node, ast.Attribute) and node.attr == "blocks"))


def _iterates_graph_blocks(node: ast.expr) -> bool:
    """``x.modules()`` / ``x.named_modules()``, or a ``blocks`` mapping iterated bare or through
    ``.values()`` / ``.items()``."""
    if _is_blocks_mapping(node):
        return True
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return False
    attr, owner = node.func.attr, node.func.value
    if attr in ("modules", "named_modules"):
        return True
    return attr in ("values", "items") and _is_blocks_mapping(owner)


def _head_class_names(node: ast.expr) -> list[str]:
    """The ``*ValueHeadBlock`` names an ``isinstance`` second argument names: one class, or
    those of a tuple of classes."""
    if isinstance(node, ast.Tuple):
        return [name for element in node.elts for name in _head_class_names(element)]
    if isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.Attribute):
        name = node.attr
    else:
        return []
    return [name] if name.endswith("ValueHeadBlock") else []


def value_head_class_scans(source: str) -> list[str]:
    """Every ``isinstance(<v>, <...>ValueHeadBlock)`` (one class or a tuple naming one) whose
    ``v`` is the variable of a loop or comprehension over a graph's modules or its blocks mapping,
    iterated bare or through ``.values()`` / ``.items()``: the shape of the scans the declared
    lookup replaced. A type question of an already resolved block is not one."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.For):
            scopes = [(node.target, node.iter, node.body)]
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            scopes = [(gen.target, gen.iter, [node]) for gen in node.generators]
        else:
            continue
        for target, iterable, body in scopes:
            if not _iterates_graph_blocks(iterable):
                continue
            names = _loop_targets(target)
            for statement in body:
                for call in ast.walk(statement):
                    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                            and call.func.id == "isinstance" and len(call.args) == 2
                            and isinstance(call.args[0], ast.Name) and call.args[0].id in names):
                        heads = _head_class_names(call.args[1])
                        if heads:
                            found.append(f"line {call.lineno}: isinstance({call.args[0].id}, {', '.join(heads)})")
    return found


REMOVED_SCANS = {
    "critic: first match over graph.modules()":
        "head = next((m for m in graph.modules() if isinstance(m, ValueHeadBlock)), None)",
    "policy: first match over self.blocks.values()":
        "for block in self.blocks.values():\n"
        "    if self._value_head is None and isinstance(block, ValueHeadBlock):\n"
        "        self._value_head = block",
    "every match over blocks.items()":
        "for owner, blocks in graphs:\n"
        "    for name, block in blocks.items():\n"
        "        if not isinstance(block, ValueHeadBlock):\n"
        "            continue",
    "q critic: list over graph.blocks.values()":
        "heads = [block for block in graph.blocks.values() if isinstance(block, ValueHeadBlock)]",
    "q critic trunk: any over trunk.blocks.values()":
        "bad = any(isinstance(block, ValueHeadBlock) for block in trunk.blocks.values())",
    "bare iteration of graph.blocks, a tuple of head classes":
        "for block in graph.blocks:\n"
        "    if isinstance(block, (LinearValueHeadBlock, CategoricalValueHeadBlock)):\n"
        "        pass",
    "bare iteration of a blocks mapping passed in":
        "for block in blocks:\n"
        "    if isinstance(block, ValueHeadBlock):\n"
        "        pass",
}

ADMITTED = {
    "a type question of the resolved head":
        "dist_head = head if isinstance(head, CategoricalValueHeadBlock) else None",
    "the Q ensemble's parameterization":
        "return isinstance(self._value_heads[0], CategoricalValueHeadBlock)",
    "recurrence is a structural property, not a role":
        "stateful = any(isinstance(m, StatefulBlock) for m in graph.modules())",
    "a declaration read":
        "writers = {name: b for name, b in blocks.items() if VALUE_KEY in bus_keys(b.outputs)}",
    "a loop over resolved heads, not over the graph":
        "for block in heads:\n"
        "    if isinstance(block, ValueHeadBlock):\n"
        "        pass",
}


@pytest.mark.parametrize("module", ROLE_SITES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_no_container_scans_the_graph_for_a_value_head_class(module):
    assert value_head_class_scans(pathlib.Path(module.__file__).read_text()) == []


@pytest.mark.parametrize("shape", sorted(REMOVED_SCANS))
def test_the_guard_detects_each_removed_scan_shape(shape):
    assert len(value_head_class_scans(REMOVED_SCANS[shape])) == 1


@pytest.mark.parametrize("shape", sorted(ADMITTED))
def test_the_guard_admits_type_questions_of_a_resolved_block(shape):
    assert value_head_class_scans(ADMITTED[shape]) == []


VALUE_HEADS_PACKAGE = "dex_rl.nn.blocks.value_heads"
BLOCKS_PACKAGE = "dex_rl.nn"
CORE_MODULES = sorted(pathlib.Path(dex_rl.core.__file__).parent.glob("*.py"))


def _within(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def _is_type_checking(test: ast.expr) -> bool:
    name = test.id if isinstance(test, ast.Name) else test.attr if isinstance(test, ast.Attribute) else None
    return name == "TYPE_CHECKING"


def package_imports(source: str, package: str, *, admit_type_checking: bool = False) -> list[str]:
    """Every import of ``package`` or a module of it, at module level or inside a function. With
    ``admit_type_checking`` the imports under ``if TYPE_CHECKING:`` are left out: they serve
    annotations and run nowhere."""
    tree = ast.parse(source)
    admitted: set[int] = set()
    if admit_type_checking:
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and _is_type_checking(node.test):
                admitted.update(id(child) for statement in node.body for child in ast.walk(statement))
    found = []
    for node in ast.walk(tree):
        if id(node) in admitted:
            continue
        if isinstance(node, ast.ImportFrom) and node.module and _within(node.module, package):
            found.append(f"line {node.lineno}: from {node.module} import ...")
        if isinstance(node, ast.Import):
            found.extend(f"line {node.lineno}: import {alias.name}" for alias in node.names
                         if _within(alias.name, package))
    return found


def value_head_imports(source: str) -> list[str]:
    """Every import of the value-head package or a module of it, at module level or inside a
    function: a container asks its one head question through the core interface and the
    successor questions through the terms it registers, so it names no value-head class."""
    return package_imports(source, VALUE_HEADS_PACKAGE)


def test_the_critic_imports_no_value_head_class():
    assert value_head_imports(pathlib.Path(pc.__file__).read_text()) == []
    assert value_head_imports("def f():\n    from dex_rl.nn.blocks.value_heads.linear import X\n") == [
        "line 2: from dex_rl.nn.blocks.value_heads.linear import ..."]
    assert value_head_imports("import dex_rl.nn.blocks.value_heads as heads\n") == [
        "line 1: import dex_rl.nn.blocks.value_heads"]
    assert value_head_imports("from dex_rl.core.types import VALUE_KEY\n") == []


@pytest.mark.parametrize("module", (composed, ppo_algo, checkpoint_module),
                         ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_the_other_containers_import_no_value_head_class(module):
    """The policy, PPO and the warm start reach the value head through its declared bus key,
    like the critic: one rule, one guard."""
    assert value_head_imports(pathlib.Path(module.__file__).read_text()) == []


@pytest.mark.parametrize("path", CORE_MODULES, ids=lambda p: p.stem)
def test_the_core_package_imports_no_block_at_runtime(path):
    """``dex_rl.core`` is the generic layer: it contracts on bus keys and core interfaces and
    names no block, so no module of it imports ``dex_rl.nn`` at runtime (an import under
    ``TYPE_CHECKING`` annotates and is admitted)."""
    assert package_imports(path.read_text(), BLOCKS_PACKAGE, admit_type_checking=True) == []


def test_the_runtime_import_guard_admits_type_checking_imports_alone():
    typed = ("from typing import TYPE_CHECKING\n"
             "if TYPE_CHECKING:\n"
             "    from dex_rl.nn.blocks.action_heads.base import ActionHeadBlock\n")
    assert package_imports(typed, BLOCKS_PACKAGE, admit_type_checking=True) == []
    assert package_imports(typed, BLOCKS_PACKAGE) == [
        "line 3: from dex_rl.nn.blocks.action_heads.base import ..."]
    assert package_imports("def f():\n    import dex_rl.nn.blocks as b\n", BLOCKS_PACKAGE, admit_type_checking=True) == [
        "line 2: import dex_rl.nn.blocks"]
    assert package_imports("from dex_rl.nn_extra import x\n", BLOCKS_PACKAGE) == []


# ── the shipped graphs resolve to the block the class scan found ────────

def _graphs(cfg: dict) -> dict[str, dict]:
    """Every block graph a run config declares, by its config path."""
    out = {}
    for owner in ("policy", "critic", "q_critic"):
        section = cfg.get(owner)
        if isinstance(section, dict) and isinstance(section.get("graph"), dict):
            out[f"{owner}.graph"] = section["graph"]
    trunk = (cfg.get("q_critic") or {}).get("trunk")
    if isinstance(trunk, dict):
        out["q_critic.trunk.graph"] = trunk["graph"]
    return out


def _writes(block: dict, key: str) -> bool:
    outputs = block["outputs"]
    return key in (outputs.values() if isinstance(outputs, dict) else outputs)


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*/dex_rl_*.yaml")), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_shipped_graph_declares_value_on_its_one_value_head(path):
    """In every shipped graph the block the class scan found (the one ``*ValueHeadBlock``) is
    the one block writing ``value``, so the declared lookup resolves to the same block; the
    off-policy actors write it nowhere and a Q trunk never does."""
    graphs = _graphs(load_yaml(path))
    assert graphs, path
    for where, graph in graphs.items():
        # ``type`` is absent only on a ``shared_with`` block, which shares another's weights
        typed = [name for name, block in graph.items() if block.get("type", "").endswith("ValueHeadBlock")]
        writers = [name for name, block in graph.items() if _writes(block, VALUE_KEY)]
        assert writers == typed and len(writers) <= 1, (where, writers, typed)
        if where in ("critic.graph", "q_critic.graph"):
            assert len(writers) == 1, where
        if where == "q_critic.trunk.graph":
            assert writers == [], where
