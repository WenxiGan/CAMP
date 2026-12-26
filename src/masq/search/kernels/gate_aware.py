"""Rejection-filter inner-kernel proposals through the offline memory gate.

A veto closes the inner ask/tell pair with `status="rejected"` and spends no
evaluation budget. Rank-MLP deduplicates rejected proposals without adding
them to surrogate training. The outer loop sees feasible proposals unless the
bounded escape hatch is reached.
"""

from __future__ import annotations

from masq.models import PrecisionConfig, Tier
from masq.search.gate import GateFn
from masq.search.kernels.base import Kernel, Trial

MAX_VETOES_DEFAULT = 1024
"""Escape hatch: after this many consecutive vetoes, return the
infeasible proposal unchanged — the outer loop records it as a rejected
trial, preserving the screened_out path for degenerate gates instead of
looping forever."""

VETO_SCORE = 0.0
"""Placeholder attached to vetoed trials. Rank-MLP excludes trials with
`status="rejected"` from surrogate training, so this value is never ranked."""


class GateAwareKernel:
    """Kernel wrapper: rejection-sample `suggest()` through the memory gate.

    Rank-MLP records vetoed assignments for deduplication while surrogate
    training uses only feasible, scored trials.
    """

    def __init__(
        self,
        inner: Kernel,
        gate: GateFn,
        *,
        max_vetoes: int = MAX_VETOES_DEFAULT,
    ) -> None:
        self._inner = inner
        self._gate = gate
        self._max_vetoes = max_vetoes
        self.veto_count = 0  # diagnostics: vetoes since construction

    def suggest(self, history: list[Trial]) -> dict[str, Tier]:
        for _ in range(self._max_vetoes):
            assignment = self._inner.suggest(history)
            probe = PrecisionConfig("gate_probe", dict(assignment))
            if self._gate(probe):
                return assignment
            self.veto_count += 1
            # Close the vetoed proposal so the inner kernel's sequential
            # ask/tell invariant holds; rejected trials are not ranked.
            self._inner.tell(
                Trial(
                    trial_id=-1,
                    assignment=dict(assignment),
                    cfg=probe,
                    score=VETO_SCORE,
                    status="rejected",
                    budget_charged=0,
                )
            )
        # Escape hatch: one more suggestion, pending left open so the outer
        # loop's tell (it records this proposal as a rejected trial) closes
        # it — the ask/tell invariant survives the degenerate-gate path.
        return self._inner.suggest(history)

    def tell(self, trial: Trial) -> None:
        self._inner.tell(trial)
