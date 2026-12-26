"""M5 evaluator: cached suite scoring on the dev split (ARCHITECTURE.md §3.8).

One evaluation = config x eval seeds x full dev suite. The Evaluator
runs `harness.evaluate` once per dataset on a cache miss and aggregates
per-SEED suite scores (mean over datasets for each seed) — the pairing
the probe's drop statistics rely on. A cache hit returns the stored
score vector and is charged ZERO: a probe point is a legal config = the
search's first samples, so its reuse is free by design (method doc §2.2).

Single-charge-entry rule (the double-charging trap): the Evaluator
charges the ledger ONLY when one is wired at construction. The probe
composes `Evaluator(ledger=None)` (cache still active) with
`run_probe`'s own per-point probe charge — skipped for cached points
via `would_hit`, so the "hit charges ZERO" rule holds there too;
search/validation wire the ledger and pass the phase explicitly at
each call.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from masq.eval.harness import DEFAULT_RUNS_ROOT, evaluate
from masq.eval.ledger import PHASE_SEARCH, BudgetLedger
from masq.models import PrecisionConfig
from masq.models.registry import DEFAULT_REGISTRY_PATH

EVAL_SEEDS_DEFAULT: tuple[int, ...] = (1, 2, 3)
"""Fixed eval seeds (configs/eval/default.yaml; AGENTS.md §7)."""

CACHE_FILENAME = "evaluator_cache.json"
"""Cache file name under `cache_dir` (key -> scores + run_ids)."""


@dataclass(frozen=True)
class EvalOutcome:
    """One suite evaluation's result (cache hit or fresh run)."""

    scores: tuple[float, ...]  # per-seed suite scores, len == len(seeds)
    from_cache: bool
    run_ids: tuple[str, ...]  # per-dataset harness run id (empty on hit)


class Evaluator:
    """Dev-split suite scorer with cache and total-parity charging.

    `split` is dev-only: anything but "search" raises ValueError at
    construction (the held-out red line made architectural; Stage-3
    validation also runs on the dev split, with new seeds). The cache key
    covers config hash, seeds, split, n_tasks, datasets, system, and
    mock; with `cache_dir=None` the cache is an in-process dict (tests,
    short-lived jobs), otherwise one JSON file under `cache_dir`. Every
    hit/miss is appended to `cache_events` for the M0 trace.
    """

    def __init__(
        self,
        *,
        split: str = "search",
        seeds: Sequence[int] = EVAL_SEEDS_DEFAULT,
        n_tasks: int = 50,
        datasets: Sequence[str],
        system: str,
        registry_path: str | Path = DEFAULT_REGISTRY_PATH,
        mock: bool = True,
        ledger: BudgetLedger | None = None,
        cache_dir: str | Path | None = None,
        n_gpus: int = 2,
        n_workers: int = 1,
        gpu_pool: list[int] | None = None,
        runs_root: str | Path = DEFAULT_RUNS_ROOT,
    ) -> None:
        if split != "search":
            raise ValueError(
                "Evaluator is dev-split only (split='search'); got "
                f"{split!r}. The held-out split is never scored through M5."
            )
        if not seeds:
            raise ValueError("at least one eval seed is required")
        if not datasets:
            raise ValueError("at least one dataset is required")
        self.split = split
        self.seeds = tuple(int(s) for s in seeds)
        self.n_tasks = n_tasks
        self.datasets = tuple(datasets)
        self.system = system
        self.registry_path = registry_path
        self.mock = mock
        self.ledger = ledger
        self.n_gpus = n_gpus
        self.n_workers = n_workers
        self.gpu_pool = gpu_pool
        self.runs_root = runs_root

        self._cache_path = (
            Path(cache_dir) / CACHE_FILENAME if cache_dir is not None else None
        )
        self._cache: dict[str, dict] = {}
        if self._cache_path is not None and self._cache_path.exists():
            self._cache = json.loads(self._cache_path.read_text())
        self._cache_events: list[dict] = []
        self._foreign_keys: set[str] = set()

    def set_foreign_cache_hits(self, keys: set[str]) -> None:
        """Mark transfused cache entries as foreign to this arm.

        The first hit of a foreign key in this arm charges 1 logical
        evaluation on the wired ledger (the cached scores are returned —
        no GPU compute), then the key turns own so later hits are free.
        Warm-starting from another arm's history therefore never buys
        extra logical budget; physical GPU savings are disclosed via the
        `foreign_hit` cache events.
        """
        self._foreign_keys = set(keys)

    @property
    def cache_events(self) -> list[dict]:
        """Hit/miss audit trail (for the M0 trace; a copy)."""
        return list(self._cache_events)

    def _cache_key(self, cfg: PrecisionConfig) -> str:
        payload = {
            "config_hash": cfg.config_hash(),
            "seeds": list(self.seeds),
            "split": self.split,
            "n_tasks": self.n_tasks,
            "datasets": list(self.datasets),
            "system": self.system,
            "mock": self.mock,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()

    def _persist_cache(self) -> None:
        if self._cache_path is not None:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(json.dumps(self._cache, indent=2))

    def would_hit(self, cfg: PrecisionConfig) -> bool:
        """True when `cfg`'s scores are already in the cache.

        The probe composition uses this peek to honour the "hit charges
        ZERO" rule on its own ledger charge (`run_probe` skips the probe
        charge for cached points) — the peek is pure, it never mutates
        the cache.
        """
        return self._cache_key(cfg) in self._cache

    def suite_scores(
        self, cfg: PrecisionConfig, *, phase: str = PHASE_SEARCH
    ) -> EvalOutcome:
        """Per-seed suite scores for `cfg`, from cache or fresh runs.

        A hit charges nothing. A miss charges 1 to `phase` on the wired
        ledger (BEFORE evaluating, so an exhausted budget raises
        `BudgetExhausted` without spending compute; no ledger wired = no
        charging — the probe composition), then runs the harness once per
        dataset and stores the per-seed suite means in the cache.
        """
        key = self._cache_key(cfg)
        hit = self._cache.get(key)
        if hit is not None:
            foreign = key in self._foreign_keys
            charged = 0
            if foreign:
                if self.ledger is not None:
                    self.ledger.charge(phase, 1)
                    charged = 1
                self._foreign_keys.discard(key)
            outcome = EvalOutcome(
                scores=tuple(float(s) for s in hit["scores"]),
                from_cache=True,
                run_ids=tuple(hit["run_ids"]),
            )
            self._cache_events.append(
                {
                    "event": "foreign_hit" if foreign else "hit",
                    "phase": phase,
                    "config_name": cfg.name,
                    "config_hash": cfg.config_hash(),
                    "key": key,
                    "charged": charged,
                }
            )
            return outcome

        if self.ledger is not None:
            self.ledger.charge(phase, 1)
        per_dataset: list[list[float]] = []
        run_ids: list[str] = []
        for dataset in self.datasets:
            record = evaluate(
                cfg,
                split=self.split,
                mode="e2e",
                n_tasks=self.n_tasks,
                seeds=list(self.seeds),
                system=self.system,
                registry_path=self.registry_path,
                mock=self.mock,
                dataset=dataset,
                n_gpus=self.n_gpus,
                n_workers=self.n_workers,
                gpu_pool=self.gpu_pool,
                runs_root=self.runs_root,
            )
            run_ids.append(record.run_id)
            per_dataset.append([float(s) for s in record.metrics["per_seed"]])
        scores = tuple(
            statistics.mean(per_dataset[d][i] for d in range(len(per_dataset)))
            for i in range(len(self.seeds))
        )
        self._cache[key] = {"scores": list(scores), "run_ids": run_ids}
        self._persist_cache()
        self._cache_events.append(
            {
                "event": "miss",
                "phase": phase,
                "config_name": cfg.name,
                "config_hash": cfg.config_hash(),
                "key": key,
                "charged": 1 if self.ledger is not None else 0,
                "run_ids": list(run_ids),
            }
        )
        return EvalOutcome(
            scores=scores, from_cache=False, run_ids=tuple(run_ids)
        )

    def score(self, cfg: PrecisionConfig, *, phase: str = PHASE_SEARCH) -> float:
        """Suite score: mean over seeds of the per-seed suite means.

        The objective is pure suite accuracy — score_std stays in the
        harness metrics and never enters here (AGENTS.md §7).
        """
        return statistics.mean(self.suite_scores(cfg, phase=phase).scores)
