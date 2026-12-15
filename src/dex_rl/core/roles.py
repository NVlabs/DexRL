"""Blocks resolved by the bus key they declare, never by class.

A container -- the state-value critic, the policy, the Q ensemble -- contracts on a bus key:
its value head is whatever block writes ``value``, because ``value`` is the key it reads the
estimate from. So it finds that block by reading the graph's declared ``outputs``, the same
declaration the graph executes, instead of scanning the module tree for a class. A class scan accepts a head of the right class writing another key and misses a
block of another class writing the right one, and two scans with different rules (recursive
and first, top-level and every) resolve differently on the same graph. The question a
container asks after the lookup -- does this head emit a return distribution -- is a type
question asked of the one resolved block and refused by name when the answer is no.
"""

from typing import Literal, Mapping, overload

from neural_blocks.core.block import Block
from neural_blocks.core.spec import bus_keys


def blocks_writing(blocks: Mapping[str, Block], key: str) -> dict[str, Block]:
    """The blocks of a graph (``graph.blocks``: name -> block, in graph order) whose declared
    ``outputs`` write the bus key ``key``."""
    return {name: block for name, block in blocks.items() if key in bus_keys(block.outputs)}


@overload
def one_block(
    blocks: Mapping[str, Block], key: str, *, owner: str, optional: Literal[False] = False
) -> tuple[str, Block]: ...
@overload
def one_block(
    blocks: Mapping[str, Block], key: str, *, owner: str, optional: Literal[True]
) -> tuple[str, Block] | None: ...


def one_block(blocks, key, *, owner, optional=False):
    """The one block of ``owner``'s graph whose declared outputs write the bus key ``key``, as
    ``(name, block)``.

    Args:
        blocks: The graph's blocks, name -> block (``graph.blocks``).
        key: The bus key the role is known by (``VALUE_KEY`` for a value head).
        owner: Who asks, named in the refusal -- the config block (``privileged_critic``,
            ``q_critic.graph``) or the graph's owner (``policy``).
        optional: Whether a graph with no writer is legal (a policy without a value head); the
            lookup then returns ``None`` for it. Two writers are refused either way.

    Raises:
        ValueError: Several blocks write ``key`` (each later one would overwrite the earlier
            one's tensor on the bus), or none does and the block is not ``optional``; the
            message names the owner, the key and the blocks.
    """
    found = blocks_writing(blocks, key)
    if len(found) > 1:
        raise ValueError(
            f"{owner}: {len(found)} blocks write {key!r} ({list(found)}); exactly one must, "
            f"each later one would overwrite the earlier one's tensor on the bus"
        )
    if not found:
        if optional:
            return None
        raise ValueError(
            f"{owner}: no block writes {key!r} (blocks: {list(blocks)}); exactly one must"
        )
    return next(iter(found.items()))
