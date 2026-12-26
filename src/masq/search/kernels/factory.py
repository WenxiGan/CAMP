"""Kernel factory for the CAMP Rank-MLP search."""

from __future__ import annotations

from collections.abc import Callable

from masq.models import Tier
from masq.search.kernels.base import Kernel
from masq.search.kernels.rank_surrogate import RankSurrogateKernel

KERNEL_NAMES = ("rank_mlp",)
ConstraintFn = Callable[[dict[str, Tier]], float]


def build_kernel(
    name: str,
    tiers: dict[str, list[Tier]],
    seed: int,
    *,
    constraint: ConstraintFn | None = None,
) -> Kernel:
    """Build the seeded Rank-MLP kernel."""
    if name != "rank_mlp":
        raise ValueError(f"unknown kernel {name!r}; choose from {KERNEL_NAMES}")
    if constraint is None:
        raise ValueError("rank_mlp requires a feasibility constraint")
    return RankSurrogateKernel(tiers, seed, constraint, backend=name)
