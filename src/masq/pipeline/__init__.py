"""End-to-end multi-agent task runner + tracing.

Single entry point `run_task`: (config, task) -> final answer + full
trace + per-agent resource usage. Interface: ARCHITECTURE.md §3.3.
"""

from masq.pipeline.runner import AgentResources, PipelineResult, run_task

__all__ = ["AgentResources", "PipelineResult", "run_task"]
