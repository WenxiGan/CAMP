"""End-to-end pipeline runner: (config, task) -> result + resources.

Single entry point consumed by the eval harness (masq.eval). Thin
composition of registry + graph + orchestrator; adds per-agent resource
usage. Mock-mode resources are SIMULATED (constants below), not
measurements — real mode measures via vLLM/torch (ARCHITECTURE.md §7).
Mock execution is serial in topological order, so e2e latency is the sum
of per-agent latencies (parallel branches are not overlapped).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from masq.agents.graph import load_dependency_graph
from masq.agents.orchestrator import run
from masq.agents.types import Task, Trace
from masq.models.registry import DEFAULT_REGISTRY_PATH, ModelRegistry
from masq.models.types import PrecisionConfig, Tier
from masq.models.vram import estimate_slot_vram_gb

# --- mock resource simulation (estimates, not measurements) ---
MOCK_BASE_MS = 2.0
MOCK_MS_PER_PARAM_B = 8.0
MOCK_SPEED: dict[Tier, float] = {
    "fp": 1.0,
    "int8": 1.8,
    "int4": 3.0,
    "prune-1/8": 1.2,
    "prune-1/4": 1.5,
}
MOCK_COMPLETION_TOKENS = 64


@dataclass(frozen=True)
class AgentResources:
    """Resource usage of one agent; VRAM is estimator currency in both
    mock and real mode (physical server sharing, when active, is reported
    separately by the harness as physical_vram_gb)."""

    slot: str
    vram_gb: float
    latency_ms: float
    tokens: int


@dataclass
class PipelineResult:
    """Everything one end-to-end task run produces."""

    task_id: str
    final_answer: str
    trace: Trace
    resources: list[AgentResources] = field(default_factory=list)

    @property
    def total_vram_gb(self) -> float:
        """Sum of per-agent peak VRAM (ARCHITECTURE.md §7 accounting)."""
        return sum(r.vram_gb for r in self.resources)

    @property
    def e2e_latency_ms(self) -> float:
        """Serial topological execution: sum of per-agent latencies."""
        return sum(r.latency_ms for r in self.resources)

    @property
    def throughput_toks(self) -> float:
        """Tokens per second over the whole run."""
        total_tokens = sum(r.tokens for r in self.resources)
        return total_tokens / (self.e2e_latency_ms / 1000.0)


def _mock_resources(
    cfg: PrecisionConfig, registry: ModelRegistry
) -> list[AgentResources]:
    resources = []
    for slot, precision in sorted(cfg.assignments.items()):
        params_b = registry.spec(slot).params_b
        latency = MOCK_BASE_MS + params_b * MOCK_MS_PER_PARAM_B / MOCK_SPEED.get(
            precision,
            1.0,  # unknown tiers simulate at fp speed
        )
        resources.append(
            AgentResources(
                slot=slot,
                vram_gb=estimate_slot_vram_gb(params_b, precision),
                latency_ms=latency,
                tokens=MOCK_COMPLETION_TOKENS,
            )
        )
    return resources


def _real_resources(
    cfg: PrecisionConfig,
    registry: ModelRegistry,
    stats_sink: list[tuple[str, float, int]] | None = None,
) -> list[AgentResources]:
    """Measured per-agent resources of one task run (real mode).

    Latency/tokens come from `stats_sink` when given (the concurrency-safe
    path: entries belong unambiguously to this task). Without a sink —
    serial execution only — each served model's last-call stats are used.
    VRAM is the per-server peak measured by the cluster at startup
    (weights + KV pool).
    """
    stats = (
        {slot: (latency_ms, tokens) for slot, latency_ms, tokens in stats_sink}
        if stats_sink is not None
        else {}
    )
    resources = []
    for slot, precision in sorted(cfg.assignments.items()):
        model = registry.load(slot, precision, mock=False)
        latency_ms, tokens = stats.get(slot, (model.last_latency_ms, model.last_tokens))
        resources.append(
            AgentResources(
                slot=slot,
                vram_gb=model.vram_gb,
                latency_ms=latency_ms,
                tokens=tokens,
            )
        )
    return resources


def run_task(
    cfg: PrecisionConfig,
    task: Task,
    *,
    system: str,
    seed: int,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    mock: bool = True,
    stats_sink: list[tuple[str, float, int]] | None = None,
    orchestrator: str = "native",
) -> PipelineResult:
    """Run one task end to end under a precision config.

    Loads the registry and dependency graph for `system`, executes via
    the orchestrator, and attaches per-agent resource usage. Real mode
    requires an active `ServingCluster` attached to the registry. In real
    mode, pass a fresh `stats_sink` per task when running tasks
    concurrently — per-call stats then stay attributable to this task.
    This reproduction bundle supports the native topological executor.
    """
    registry = ModelRegistry.from_yaml(registry_path, system=system)
    graph = load_dependency_graph(system, registry_path=registry_path)
    if orchestrator != "native":
        raise ValueError("this bundle supports only orchestrator='native'")
    trace = run(
        task,
        cfg,
        registry=registry,
        graph=graph,
        seed=seed,
        mock=mock,
        stats_sink=stats_sink,
    )
    resources = (
        _mock_resources(cfg, registry)
        if mock
        else _real_resources(cfg, registry, stats_sink)
    )
    return PipelineResult(
        task_id=task.id,
        final_answer=trace.final_answer,
        trace=trace,
        resources=resources,
    )
