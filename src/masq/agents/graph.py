"""Dependency-graph loading and export (D3).

The graph is part of the system definition: each named system in
`configs/precision/registry.yaml` carries an `edges` list. The graph is a
first-class object consumed by orchestration and analysis (the v2 graph
prior that read it is deleted — AGENTS.md §11.6).
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import yaml
from networkx.readwrite import node_link_data

from masq.models.registry import DEFAULT_REGISTRY_PATH
from masq.models.types import ConfigError


def load_dependency_graph(
    system: str, *, registry_path: str | Path = DEFAULT_REGISTRY_PATH
) -> nx.DiGraph:
    """Load a system's dependency graph as a DAG of agent slots.

    Raises `ConfigError` if an edge references an unknown slot or the
    edges form a cycle. Slots without edges are included as isolated
    nodes (they receive the task prompt as sources).
    """
    raw = yaml.safe_load(Path(registry_path).read_text())
    systems = (raw or {}).get("systems", {})
    if system not in systems:
        raise ConfigError(f"unknown system {system!r} in {registry_path}")
    definition = systems[system]
    slots = {k for k in definition if k != "edges"}
    edges = definition.get("edges") or []

    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(slots))
    for edge in edges:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            raise ConfigError(f"system {system!r}: malformed edge {edge!r}")
        src, dst = edge
        unknown = {src, dst} - slots
        if unknown:
            raise ConfigError(
                f"system {system!r}: edge {edge!r} references unknown "
                f"slots {sorted(unknown)}"
            )
        graph.add_edge(src, dst)

    if not nx.is_directed_acyclic_graph(graph):
        raise ConfigError(f"system {system!r}: dependency graph has a cycle")
    return graph


def export_graph(graph: nx.DiGraph) -> dict:
    """JSON-serializable node-link export (reports, graph inspection)."""
    return node_link_data(graph, edges="edges")
