"""The Agent wrapper: one model slot, one generation step."""

from __future__ import annotations

from masq.models.registry import Model


class Agent:
    """Thin wrapper binding a slot name to its loaded model."""

    def __init__(self, slot: str, model: Model) -> None:
        self.slot = slot
        self.model = model

    def act(
        self,
        prompt: str,
        *,
        seed: int,
        stats_sink: list[tuple[str, float, int]] | None = None,
    ) -> str:
        """Produce this agent's output for a composed prompt."""
        return self.model.generate(prompt, seed=seed, stats_sink=stats_sink)
