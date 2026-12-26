"""Rank-MLP kernel, wrappers, and search trial types."""

from masq.search.kernels.base import (
    Kernel,
    ProposalsExhausted,
    Trial,
    TrialStatus,
)
from masq.search.kernels.dedup import DedupKernel
from masq.search.kernels.factory import KERNEL_NAMES, build_kernel
from masq.search.kernels.gate_aware import GateAwareKernel
from masq.search.kernels.rank_surrogate import (
    N_STARTUP_TRIALS,
    RankSurrogateKernel,
    eq1_iii_preference_order,
    preference_labels,
    softmax_stable,
)

__all__ = [
    "KERNEL_NAMES",
    "DedupKernel",
    "GateAwareKernel",
    "Kernel",
    "N_STARTUP_TRIALS",
    "ProposalsExhausted",
    "RankSurrogateKernel",
    "Trial",
    "TrialStatus",
    "build_kernel",
    "eq1_iii_preference_order",
    "preference_labels",
    "softmax_stable",
]
