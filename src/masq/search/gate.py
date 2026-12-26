"""VRAM pre-flight gate (M4): hard rejection before any run is scheduled.

Over-budget configs crash, they do not "score worse" — so they are
rejected up front (AGENTS.md §11.7), spending zero evaluation budget.
Uses the estimator from masq.models (estimate, not measurement; §7).
The budget is either absolute GB or rho x the uniform-fp total
(ARCHITECTURE.md §3.7).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import yaml

from masq.models import (
    PrecisionConfig,
    estimate_slot_vram_gb,
    estimate_vram_gb,
    measured_vram_gb,
)
from masq.models.registry import ModelRegistry, resolve_model_path

GateFn = Callable[[PrecisionConfig], bool]


def load_physical_vram_table(path: str | Path) -> dict[str, float]:
    """Load measured per-instance GiB costs and expand model-root anchors."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    entries = raw.get("physical_vram_gb")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("gate: physical table needs a physical_vram_gb mapping")
    return {
        str(resolve_model_path(str(model_path))): float(value)
        for model_path, value in entries.items()
    }


def uniform_fp_vram_gb(registry: ModelRegistry) -> float:
    """Estimated total VRAM of the all-fp system — the rho = 1 reference."""
    return sum(
        estimate_slot_vram_gb(registry.spec(slot).params_b, "fp")
        for slot in registry.slots
    )


def make_vram_cost(
    registry: ModelRegistry,
    physical_vram_table: str | Path | None = None,
) -> Callable[[PrecisionConfig], float]:
    """Build the exact cost function used by the gate and finalist ties."""
    physical_by_path = None
    if physical_vram_table is not None:
        physical_by_path = load_physical_vram_table(physical_vram_table)

    def cost(cfg: PrecisionConfig) -> float:
        return (
            measured_vram_gb(cfg, registry, physical_by_path)
            if physical_by_path is not None
            else estimate_vram_gb(cfg, registry)
        )

    return cost


def make_gate(
    registry: ModelRegistry,
    *,
    budget_gb: float | None = None,
    rho: float | None = None,
    physical_vram_table: str | Path | None = None,
) -> GateFn:
    """Return a pre-evaluation estimated- or measured-static VRAM gate.

    Exactly one budget form is required: `budget_gb` (absolute) or `rho`
    (difficulty; budget = rho x uniform-fp total, so rho = 1 admits the
    all-fp system exactly). A physical table requires absolute `budget_gb`;
    its per-path warmed static measurements are summed once per shared
    instance. Final deployment peaks still require separate measurement.
    """
    if (budget_gb is None) == (rho is None):
        raise ValueError("gate: exactly one of budget_gb / rho is required")
    if physical_vram_table is not None and budget_gb is None:
        raise ValueError("gate: physical_vram_table requires budget_gb, not rho")
    budget = (
        budget_gb if budget_gb is not None else rho * uniform_fp_vram_gb(registry)
    )
    cost = make_vram_cost(registry, physical_vram_table)

    def gate(cfg: PrecisionConfig) -> bool:
        return cost(cfg) <= budget

    return gate
