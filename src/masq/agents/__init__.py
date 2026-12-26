"""Agent wrappers (N from config) + orchestration + dependency graph.

Owns the dependency graph as a first-class object and intermediate-output
capture hooks (cascade analysis, D3). Interface: ARCHITECTURE.md §3.2.
"""

from masq.agents.agent import Agent
from masq.agents.graph import export_graph, load_dependency_graph
from masq.agents.orchestrator import run
from masq.agents.types import Message, Task, Trace

__all__ = [
    "Agent",
    "Message",
    "Task",
    "Trace",
    "export_graph",
    "load_dependency_graph",
    "run",
]
