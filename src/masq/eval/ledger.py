"""Per-arm budget ledger (total-parity accounting, ARCHITECTURE.md §3.8).

One `BudgetLedger` per experiment arm: probe evaluations, screening
rejections, search evaluations, and validation evaluations all charge the
arm's single `budget_evals` (AGENTS.md §7). The budget unit is ONE
evaluation = config x k eval seeds x full dev suite (§7); phase
proportions are audit fields, no a-priori caps.

This is the minimal version required by M1 probing (TASK-104); the M5
cache and the remaining call sites land with the Evaluator (TASK-107).
"""

from __future__ import annotations

from dataclasses import dataclass, field

PHASE_PROBE = "probe"
PHASE_SCREEN_REJECTIONS = "screen_rejections"
PHASE_SEARCH = "search"
PHASE_VALIDATE = "validate"

PHASES: tuple[str, ...] = (
    PHASE_PROBE,
    PHASE_SCREEN_REJECTIONS,
    PHASE_SEARCH,
    PHASE_VALIDATE,
)
"""The chargeable phases of one arm's total-parity budget."""


class BudgetExhausted(RuntimeError):
    """A charge would exceed the arm's `budget_evals`."""


@dataclass
class BudgetLedger:
    """Append-only evaluation counter for one experiment arm.

    `counts` maps phase -> number of evaluations charged; every phase of
    `PHASES` starts at zero. `charge` is the only mutation; it raises
    `BudgetExhausted` instead of letting the total pass `budget_evals`.
    """

    budget_evals: int
    counts: dict[str, int] = field(
        default_factory=lambda: {phase: 0 for phase in PHASES}
    )

    def charge(self, phase: str, n: int = 1) -> None:
        """Charge `n` evaluations to `phase`.

        Raises KeyError on an unknown phase and BudgetExhausted when the
        charge would exceed `budget_evals` (nothing is charged then).
        """
        if phase not in PHASES:
            raise KeyError(f"unknown budget phase {phase!r}; known: {list(PHASES)}")
        if n < 0:
            raise ValueError(f"charge must be non-negative, got {n}")
        if self.total + n > self.budget_evals:
            raise BudgetExhausted(
                f"charging {n} to {phase!r} would exceed budget_evals="
                f"{self.budget_evals} (spent {self.total})"
            )
        self.counts[phase] += n

    def refund(self, phase: str, n: int = 1) -> None:
        """Return a pre-charged evaluation that never ran on hardware."""
        if phase not in PHASES:
            raise KeyError(f"unknown budget phase {phase!r}; known: {list(PHASES)}")
        if n < 0 or n > self.counts[phase]:
            raise ValueError(f"cannot refund {n} from {phase!r} ({self.counts[phase]})")
        self.counts[phase] -= n

    @property
    def total(self) -> int:
        """Total evaluations charged across all phases."""
        return sum(self.counts.values())

    def remaining(self) -> int:
        """Evaluations still chargeable under `budget_evals`."""
        return self.budget_evals - self.total

    def to_dict(self) -> dict:
        """Serialize for run records (ARCHITECTURE.md §5 budget_ledger)."""
        return {
            "budget_evals": self.budget_evals,
            **{phase: self.counts[phase] for phase in PHASES},
            "total": self.total,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BudgetLedger":
        """Restore a ledger from `to_dict` output (checkpoint resume).

        Only the per-phase counts are taken; `budget_evals` always comes
        from the current arm config, never from the checkpoint."""
        return cls(
            budget_evals=int(d["budget_evals"]),
            counts={phase: int(d.get(phase, 0)) for phase in PHASES},
        )
