"""Final validation: top-k x new-seed paired re-evaluation (ARCHITECTURE.md §3.9).

The three rules (method doc §2.4):

1. The re-evaluation score is the ONLY champion criterion; search scores
   only select the finalists (winner's-curse defense — the search score is
   an optimistically biased estimate and never enters the final verdict).
2. The new seeds are paired across finalists: ONE Evaluator instance
   (built by `make_evaluator(new_seeds)`) scores every finalist on the
   SAME seed batch. The new seeds must be disjoint from the search eval
   seeds — the iron rule; overlap is a ConfigError, otherwise the
   winner's-curse defense is defense in name only.
3. Ties (|diff| < 1 x the leader's re-eval std, the σ_sys estimate):
   smaller VRAM wins; still tied: the looser tier order wins; still tied:
   config-hash lexicographic order (deterministic fallback).

Charging follows the probe composition (Evaluator's single-charge-entry
rule): `make_evaluator` should return an Evaluator WITHOUT a wired
ledger; each cache miss is charged here to the passed ledger (validate
phase). Validation runs on the dev split with new seeds — it is NOT a
held-out touch (boundary 3).
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cmp_to_key
from pathlib import Path

from masq.eval import Evaluator
from masq.eval.ledger import PHASE_VALIDATE, BudgetLedger
from masq.models import ConfigError, ModelRegistry, PrecisionConfig
from masq.models.vram import estimate_vram_gb
from masq.search.kernels.base import Trial

NEW_EVAL_SEEDS_DEFAULT: tuple[int, ...] = (101, 102, 103, 104, 105)
"""Validation seeds — disjoint from the eval seeds [1, 2, 3] (AGENTS.md §11.2)."""


@dataclass(frozen=True)
class FinalistResult:
    """One finalist's search score and paired re-evaluation outcome."""

    cfg: PrecisionConfig
    search_score: float  # selection only — never a champion criterion
    reeval_scores: tuple[float, ...]  # one suite score per new seed, paired
    reeval_mean: float
    reeval_std: float  # σ_sys estimate: std over the new seeds


@dataclass
class ValidationResult:
    """Self-describing validation artifact (run record, ARCHITECTURE.md §5).

    Empty state (2026-09-21): a trajectory whose search phase produced
    zero complete trials (a rejection storm or a fully gated-out space
    burned the whole share) has no finalists — `champion` is None and
    `champion_score` is NaN (`ValidationResult.empty`). This is a
    legitimate experimental outcome (the run record marks the trajectory
    "screened_out"), not an error.
    """

    finalists: list[FinalistResult]  # final ranking: champion first
    champion: PrecisionConfig | None  # None on a screened-out trajectory
    champion_score: float  # == finalists[0].reeval_mean (NaN when empty)
    rank_flips: int  # discordant pairs: search ranking vs re-eval ranking
    new_seeds: tuple[int, ...]
    # meta: eval_seeds_used, disjointness proof, per-finalist audit
    # (vram_gb, tier_order_sum, ranks), budget ledger snapshot.
    meta: dict = field(default_factory=dict)

    @classmethod
    def empty(
        cls,
        new_seeds: Sequence[int],
        *,
        eval_seeds_used: Sequence[int],
        top_k: int,
        reason: str,
    ) -> "ValidationResult":
        """The screened-out trajectory: no finalists, no champion.

        Carries the same meta provenance fields as a normal result so
        downstream analysis can tell an honest empty from a missing file.
        """
        return cls(
            finalists=[],
            champion=None,
            champion_score=float("nan"),
            rank_flips=0,
            new_seeds=tuple(int(s) for s in new_seeds),
            meta={
                "eval_seeds_used": [int(s) for s in eval_seeds_used],
                "new_seeds": [int(s) for s in new_seeds],
                "seeds_disjoint": True,  # no evaluation happened at all
                "top_k": top_k,
                "finalist_audit": [],
                "budget_ledger": None,
                "screened_out": True,
                "reason": reason,
            },
        )

    def to_dict(self) -> dict:
        """JSON-serializable payload (run record and checkpoint resume)."""
        return {
            "champion": (
                None
                if self.champion is None
                else {
                    "name": self.champion.name,
                    "config_hash": self.champion.config_hash(),
                    "assignments": dict(self.champion.assignments),
                }
            ),
            # NaN has no JSON literal; the empty state serializes as null.
            "champion_score": (
                None
                if math.isnan(self.champion_score)
                else self.champion_score
            ),
            "rank_flips": self.rank_flips,
            "new_seeds": list(self.new_seeds),
            "finalists": [
                {
                    "name": f.cfg.name,
                    "config_hash": f.cfg.config_hash(),
                    "assignments": dict(f.cfg.assignments),
                    "search_score": f.search_score,
                    "reeval_scores": list(f.reeval_scores),
                    "reeval_mean": f.reeval_mean,
                    "reeval_std": f.reeval_std,
                }
                for f in self.finalists
            ],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ValidationResult":
        """Inverse of `to_dict` (checkpoint resume); configs rebuilt from
        name+assignments. The empty (screened-out) state round-trips as
        champion null / champion_score null."""
        finalists = [
            FinalistResult(
                cfg=PrecisionConfig(f["name"], dict(f["assignments"])),
                search_score=float(f["search_score"]),
                reeval_scores=tuple(float(s) for s in f["reeval_scores"]),
                reeval_mean=float(f["reeval_mean"]),
                reeval_std=float(f["reeval_std"]),
            )
            for f in payload["finalists"]
        ]
        champion = payload["champion"]
        champion_score = payload["champion_score"]
        return cls(
            finalists=finalists,
            champion=(
                None
                if champion is None
                else PrecisionConfig(
                    champion["name"], dict(champion["assignments"])
                )
            ),
            champion_score=(
                float("nan") if champion_score is None else float(champion_score)
            ),
            rank_flips=int(payload["rank_flips"]),
            new_seeds=tuple(int(s) for s in payload["new_seeds"]),
            meta=dict(payload.get("meta", {})),
        )

    def to_json(self, path: str | Path) -> None:
        """Write the result as one self-describing JSON document."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2))


def _select_finalists(trials: list[Trial], top_k: int) -> list[Trial]:
    """Complete trials by score desc, deduplicated by config_hash, top_k kept.

    Score ties resolve by config_hash so selection is deterministic.
    """
    scored = [t for t in trials if t.status == "complete" and t.score is not None]
    scored.sort(key=lambda t: (-float(t.score), t.cfg.config_hash()))
    seen: set[str] = set()
    finalists: list[Trial] = []
    for trial in scored:
        h = trial.cfg.config_hash()
        if h in seen:
            continue
        seen.add(h)
        finalists.append(trial)
        if len(finalists) == top_k:
            break
    return finalists


def _tier_order_sum(cfg: PrecisionConfig, registry: ModelRegistry) -> int:
    """Σ over slots of the tier's index in the slot menu.

    Tier menus are ordered by VRAM descending (fp first), so a smaller
    sum = less compression = the looser config.
    """
    return sum(
        registry.tiers_of(slot).index(tier)
        for slot, tier in cfg.assignments.items()
    )


def validate_finalists(
    trials: list[Trial],
    make_evaluator: Callable[[Sequence[int]], Evaluator],
    *,
    registry: ModelRegistry,
    eval_seeds_used: Sequence[int],
    top_k: int = 3,
    new_seeds: Sequence[int] = NEW_EVAL_SEEDS_DEFAULT,
    ledger: BudgetLedger | None = None,
    vram_cost: Callable[[PrecisionConfig], float] | None = None,
) -> ValidationResult:
    """Re-evaluate the search's top-`top_k` configs on paired new seeds.

    `make_evaluator` builds ONE Evaluator bound to `new_seeds` (dev split)
    that scores every finalist — the pairing of rule 2. Each cache miss is
    charged to `ledger` (validate phase) unless the evaluator carries its
    own wired ledger (single-charge-entry rule). `eval_seeds_used` is the
    search's eval-seed set; any overlap with `new_seeds` is a ConfigError.
    """
    seeds = tuple(int(s) for s in new_seeds)
    if not seeds:
        raise ConfigError("at least one new validation seed is required")
    if top_k < 1:
        raise ConfigError(f"top_k must be >= 1, got {top_k}")
    overlap = sorted(set(seeds) & {int(s) for s in eval_seeds_used})
    if overlap:
        raise ConfigError(
            f"validation seeds must be disjoint from the search eval seeds "
            f"(iron rule, method doc §2.4); overlap: {overlap}"
        )

    selected = _select_finalists(trials, top_k)
    if not selected:
        raise ConfigError("no complete trials to validate")

    evaluator = make_evaluator(seeds)
    finalists: list[FinalistResult] = []
    for trial in selected:
        outcome = evaluator.suite_scores(trial.cfg, phase=PHASE_VALIDATE)
        if (
            not outcome.from_cache
            and ledger is not None
            and getattr(evaluator, "ledger", None) is None
        ):
            ledger.charge(PHASE_VALIDATE)
        scores = tuple(float(s) for s in outcome.scores)
        finalists.append(
            FinalistResult(
                cfg=trial.cfg,
                search_score=float(trial.score),
                reeval_scores=scores,
                reeval_mean=statistics.mean(scores),
                reeval_std=statistics.stdev(scores) if len(scores) > 1 else 0.0,
            )
        )

    cost = vram_cost or (lambda cfg: estimate_vram_gb(cfg, registry))
    vram = {f.cfg.config_hash(): cost(f.cfg) for f in finalists}
    tier_sum = {
        f.cfg.config_hash(): _tier_order_sum(f.cfg, registry) for f in finalists
    }

    def _cmp(a: FinalistResult, b: FinalistResult) -> int:
        diff = a.reeval_mean - b.reeval_mean
        if diff != 0.0:
            leader_std = a.reeval_std if diff > 0 else b.reeval_std
            if abs(diff) >= leader_std:
                return -1 if diff > 0 else 1
        # Accuracy indistinguishable (|diff| < 1σ_sys of the leader, or
        # exactly equal): smaller VRAM wins (method doc §2.4 rule 3).
        va, vb = vram[a.cfg.config_hash()], vram[b.cfg.config_hash()]
        if va != vb:
            return -1 if va < vb else 1
        # Still tied: the looser tier order wins (smaller menu-index sum).
        ta, tb = tier_sum[a.cfg.config_hash()], tier_sum[b.cfg.config_hash()]
        if ta != tb:
            return -1 if ta < tb else 1
        # Deterministic fallback: config-hash lexicographic order carries no
        # semantic content — it only guarantees a reproducible verdict.
        ha, hb = a.cfg.config_hash(), b.cfg.config_hash()
        return (ha > hb) - (ha < hb)

    finalists.sort(key=cmp_to_key(_cmp))

    # Kendall discordant pairs between the search ranking (search_score
    # desc, hash tiebreak) and the final re-eval ranking.
    search_rank = {
        f.cfg.config_hash(): r
        for r, f in enumerate(
            sorted(finalists, key=lambda f: (-f.search_score, f.cfg.config_hash()))
        )
    }
    rank_flips = sum(
        1
        for i in range(len(finalists))
        for j in range(i + 1, len(finalists))
        if search_rank[finalists[i].cfg.config_hash()]
        > search_rank[finalists[j].cfg.config_hash()]
    )

    meta = {
        "eval_seeds_used": [int(s) for s in eval_seeds_used],
        "new_seeds": list(seeds),
        "seeds_disjoint": True,  # overlap raises above; reaching here proves it
        "top_k": top_k,
        "finalist_audit": [
            {
                "config_hash": f.cfg.config_hash(),
                "name": f.cfg.name,
                "search_rank": search_rank[f.cfg.config_hash()],
                "reeval_rank": rank,
                "vram_gb": vram[f.cfg.config_hash()],
                "tier_order_sum": tier_sum[f.cfg.config_hash()],
            }
            for rank, f in enumerate(finalists)
        ],
        "budget_ledger": ledger.to_dict() if ledger is not None else None,
    }
    champion = finalists[0]
    return ValidationResult(
        finalists=finalists,
        champion=champion.cfg,
        champion_score=champion.reeval_mean,
        rank_flips=rank_flips,
        new_seeds=seeds,
        meta=meta,
    )
