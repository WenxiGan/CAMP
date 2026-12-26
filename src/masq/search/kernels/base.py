"""Kernel protocol and the Trial record.

Kernels propose complete assignments: `suggest` returns one tier per slot of
the system, drawn from that slot's own menu. This focused release provides the
paper's Rank-MLP surrogate kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from masq.models import PrecisionConfig, Tier

TrialStatus = Literal["complete", "rejected"]
"""Trial outcome: scored ("complete") or gate-rejected before evaluation
("rejected", score None, zero evaluation cost)."""


@dataclass
class Trial:
    """One search trial: proposal + outcome + budget accounting."""

    trial_id: int
    assignment: dict[str, Tier]
    cfg: PrecisionConfig
    score: float | None = None
    status: TrialStatus = "complete"
    budget_charged: int = 0

    def to_dict(self) -> dict:
        """JSON-serializable form for checkpoint resume."""
        return {
            "trial_id": self.trial_id,
            "assignment": dict(self.assignment),
            "cfg_name": self.cfg.name,
            "cfg_assignments": dict(self.cfg.assignments),
            "score": self.score,
            "status": self.status,
            "budget_charged": self.budget_charged,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trial":
        """Inverse of `to_dict`; PrecisionConfig rebuilt from name+assignments."""
        return cls(
            trial_id=int(d["trial_id"]),
            assignment=dict(d["assignment"]),
            cfg=PrecisionConfig(d["cfg_name"], dict(d["cfg_assignments"])),
            score=d["score"],
            status=d["status"],
            budget_charged=int(d["budget_charged"]),
        )


class ProposalsExhausted(Exception):
    """The kernel has no unseen proposals left.

    Normal trajectory termination: the search loop keeps the recorded trials
    and validation proceeds as usual. Raised by DedupKernel or
    RankSurrogateKernel; deliberately NOT a RuntimeError.
    """


class Kernel(Protocol):
    """Pluggable search kernel configured by an experiment arm."""

    def suggest(self, history: list[Trial]) -> dict[str, Tier]:
        """Propose a full-slot tier assignment: every slot, one tier each,
        from that slot's own menu."""
        ...

    def tell(self, trial: Trial) -> None:
        """Report the outcome of the last suggestion.

        Scored trials inform the kernel. GateAwareKernel supplies its internal
        veto score for proposals rejected during candidate generation.
        """
        ...
