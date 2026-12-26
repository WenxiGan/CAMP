"""Shared types for agent orchestration: tasks, messages, traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Task:
    """One end-to-end task for the multi-agent system.

    `answer` is the gold answer used by real-mode scorers (empty for the
    mock synthetic fixture, whose correctness convention is hash-based);
    `nature` tags the task family (reasoning / retrieval / long-chain) for
    per-nature reporting (EXP-001 suite validation).
    """

    id: str
    prompt: str
    answer: str = ""
    nature: str = ""


@dataclass(frozen=True)
class Message:
    """One recorded message: user→agent or agent→agent."""

    sender: str
    receiver: str
    content: str


@dataclass
class Trace:
    """Full execution record of one task (cascade-analysis input, D3).

    `messages` contains every inter-agent message in execution order;
    `prompts` maps each slot to the exact input it received (scoring and
    cascade analysis need inputs, not just outputs); `outputs` maps each
    slot to its produced text; `final_answer` is the sink node's output
    (concatenation in topological order if the graph has multiple sinks).
    """

    task_id: str
    messages: list[Message] = field(default_factory=list)
    prompts: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    final_answer: str = ""

    def to_dict(self) -> dict:
        """JSON-serializable form for run records (ARCHITECTURE.md §5)."""
        return asdict(self)
