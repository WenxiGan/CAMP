"""Suppress duplicate proposals within one search trajectory.

A suppressed proposal is closed by re-telling its recorded outcome, preserving
the inner kernel's state without appending another loop trial. After a bounded
streak of duplicates, `ProposalsExhausted` ends the trajectory normally. The
seen set is deterministic under checkpoint replay.
"""

from __future__ import annotations

from masq.models import PrecisionConfig, Tier
from masq.search.kernels.base import Kernel, ProposalsExhausted, Trial

DEDUP_MAX_CONSECUTIVE = 1024
"""Escape hatch: this many consecutive duplicate proposals declares the
kernel converged (no unseen proposals) -> ProposalsExhausted. Mirrors
MAX_VETOES_DEFAULT in kernels/gate_aware.py."""


def _key(assignment: dict[str, Tier]) -> tuple[tuple[str, Tier], ...]:
    """Canonical hashable form of one full-slot assignment."""
    return tuple(sorted(assignment.items()))


class DedupKernel:
    """Kernel wrapper: never propose the same assignment twice.

    The wrapper stack is RankSurrogateKernel -> GateAwareKernel ->
    DedupKernel. Duplicates of gate-vetoed proposals are suppressed along
    with duplicates of scored proposals.
    """

    def __init__(
        self,
        inner: Kernel,
        *,
        max_consecutive_dups: int = DEDUP_MAX_CONSECUTIVE,
    ) -> None:
        self._inner = inner
        self._max_consecutive_dups = int(max_consecutive_dups)
        self._seen: dict[tuple[tuple[str, Tier], ...], float | None] = {}
        self._pending_key: tuple[tuple[str, Tier], ...] | None = None
        self.consecutive_dups = 0  # diagnostics: current dup streak

    def suggest(self, history: list[Trial]) -> dict[str, Tier]:
        while True:
            assignment = self._inner.suggest(history)
            key = _key(assignment)
            if key not in self._seen:
                self._pending_key = key
                return assignment
            self.consecutive_dups += 1
            if self.consecutive_dups >= self._max_consecutive_dups:
                raise ProposalsExhausted(
                    f"kernel proposed {self.consecutive_dups} consecutive "
                    "duplicate assignments; declaring convergence "
                    "(no unseen proposals)"
                )
            # Close the pending ask with its recorded outcome. Rank-MLP
            # treats the repeated key as an idempotent no-op.
            score = self._seen[key]
            self._inner.tell(
                Trial(
                    trial_id=-1,
                    assignment=dict(assignment),
                    cfg=PrecisionConfig("dedup_probe", dict(assignment)),
                    score=score,
                    status="complete" if score is not None else "rejected",
                    budget_charged=0,
                )
            )

    def tell(self, trial: Trial) -> None:
        """Register the outcome; a fresh (accepted) trial ends the dup streak."""
        if self._pending_key is not None:
            self._seen[self._pending_key] = trial.score
            self._pending_key = None
        self.consecutive_dups = 0
        self._inner.tell(trial)
