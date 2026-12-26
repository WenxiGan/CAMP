"""Orchestration: topological execution over the dependency graph.

The same executor serves mock and real models — only the loader differs.
Semantics: source nodes receive the task prompt; each edge (u, v) records
a message u→v once u finishes; a node's prompt is the task prompt plus
its upstream outputs concatenated in topological order. The final answer
is the sink's output (concatenated if several sinks).
"""

from __future__ import annotations

import hashlib

import networkx as nx

from masq.agents.agent import Agent
from masq.agents.types import Message, Task, Trace
from masq.models.registry import ModelRegistry
from masq.models.types import PrecisionConfig
from masq.models.validation import validate_config


def derive_seed(base_seed: int, slot: str) -> int:
    """Per-slot generation seed, deterministic in (base_seed, slot).

    Public: the mock eval scorer recomputes per-agent expected answers
    with it (ARCHITECTURE.md §3.2).
    """
    digest = hashlib.sha256(f"{base_seed}|{slot}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31)


def run(
    task: Task,
    cfg: PrecisionConfig,
    *,
    registry: ModelRegistry,
    graph: nx.DiGraph,
    seed: int,
    mock: bool = True,
    stats_sink: list[tuple[str, float, int]] | None = None,
) -> Trace:
    """Execute one task end to end and return the full trace.

    The config is validated against the graph's node set and the
    registry's per-slot tier sets, then every slot is loaded per its
    assigned tier and executed in topological order. Every inter-agent
    message lands in the trace. `stats_sink` is forwarded to each model
    call (concurrency-safe per-call stats).
    """
    validate_config(cfg, registry=registry)
    agents = {
        slot: Agent(slot, registry.load(slot, cfg.assignments[slot], mock=mock))
        for slot in graph.nodes
    }

    trace = Trace(task_id=task.id)
    for slot in nx.topological_sort(graph):
        upstream = list(graph.predecessors(slot))
        if not upstream:
            trace.messages.append(
                Message(sender="user", receiver=slot, content=task.prompt)
            )
            prompt = task.prompt
        else:
            parts = []
            for u in upstream:  # topological order among predecessors
                content = trace.outputs[u]
                trace.messages.append(
                    Message(sender=u, receiver=slot, content=content)
                )
                parts.append(content)
            prompt = task.prompt + "\n" + "\n".join(parts)
        trace.outputs[slot] = agents[slot].act(
            prompt, seed=derive_seed(seed, slot), stats_sink=stats_sink
        )
        trace.prompts[slot] = prompt

    sinks = [n for n in graph.nodes if graph.out_degree(n) == 0]
    trace.final_answer = "\n".join(trace.outputs[s] for s in sinks)
    return trace
