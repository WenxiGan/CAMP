"""Rank-MLP search, offline VRAM gating, and the arm loop."""

from masq.search.gate import GateFn, make_gate, make_vram_cost, uniform_fp_vram_gb
from masq.search.kernels import (
    KERNEL_NAMES,
    DedupKernel,
    GateAwareKernel,
    Kernel,
    ProposalsExhausted,
    Trial,
    TrialStatus,
    build_kernel,
)

_LOOP_EXPORTS = {
    "ArmResult",
    "EvaluatorFactory",
    "EvaluatorLike",
    "LedgerLike",
    "SeedTrajectory",
    "ShareExhausted",
    "run_arm",
}

__all__ = [
    "KERNEL_NAMES",
    "ArmResult",
    "DedupKernel",
    "EvaluatorFactory",
    "EvaluatorLike",
    "GateAwareKernel",
    "GateFn",
    "Kernel",
    "LedgerLike",
    "ProposalsExhausted",
    "SeedTrajectory",
    "ShareExhausted",
    "Trial",
    "TrialStatus",
    "build_kernel",
    "make_gate",
    "make_vram_cost",
    "run_arm",
    "uniform_fp_vram_gb",
]


def __getattr__(name: str) -> object:
    """Lazy loop exports avoid the search/validation import cycle."""
    if name in _LOOP_EXPORTS:
        from masq.search import loop

        return getattr(loop, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
