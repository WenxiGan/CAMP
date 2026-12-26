"""M0 main loop (ARCHITECTURE.md §3.7): one ArmConfig drives a full arm.

Per search seed: kernel + M4 physical VRAM gate + suite scoring until the
seed's budget share is spent, then top-k fresh-seed validation per trajectory.
This bundle runs `screen: null` (no probe/screening stage). Total-parity
budget partition::

    search_budget = budget_evals - top_k * n_trajectories
    share_i       = floor(search_budget / n_trajectories)  (last takes remainder)

Search/eval separation: this module never imports the eval package. Scoring
and ledger construction enter through `EvaluatorFactory`; M0 enforces the
trajectory shares through `_ShareLedger` while search and validation charge
through that ledger interface.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import socket
import subprocess
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from masq.models import (
    ConfigError,
    ModelRegistry,
    PrecisionConfig,
    Tier,
    validate_config,
)
from masq.models.registry import DEFAULT_REGISTRY_PATH
from masq.search.arm_config import ArmConfig
from masq.search.gate import GateFn, make_gate, make_vram_cost, uniform_fp_vram_gb
from masq.search.kernels import Kernel, Trial, build_kernel
from masq.search.kernels.base import ProposalsExhausted
from masq.search.kernels.dedup import DedupKernel
from masq.search.kernels.gate_aware import GateAwareKernel

if TYPE_CHECKING:
    from masq.validate import ValidationResult

VALIDATION_SEEDS_DEFAULT: tuple[int, ...] = (101, 102, 103, 104, 105)
"""Validation seeds — mirrors masq.validate.NEW_EVAL_SEEDS_DEFAULT
(disjoint from the eval seeds [1, 2, 3], AGENTS.md §11.2)."""

_SUGGESTION_CAP_FACTOR = 100
"""Safety bound on proposals that never spend the evaluation share."""


class LedgerLike(Protocol):
    """Structural type of the per-arm budget ledger.

    The concrete class lives in the eval package, which this module must
    not import; the caller's factory builds the instance
    (`EvaluatorFactory.make_ledger`) and M0 only charges through this
    interface.
    """

    budget_evals: int
    counts: dict[str, int]

    def charge(self, phase: str, n: int = 1) -> None: ...

    def refund(self, phase: str, n: int = 1) -> None: ...

    @property
    def total(self) -> int: ...

    def remaining(self) -> int: ...

    def to_dict(self) -> dict: ...


class EvaluatorLike(Protocol):
    """Structural type of the M5 suite evaluator (built by the factory)."""

    @property
    def cache_events(self) -> list[dict]: ...

    def would_hit(self, cfg: PrecisionConfig) -> bool:
        """Pure cache peek: True when `cfg`'s scores are already cached."""
        ...

    def suite_scores(
        self, cfg: PrecisionConfig, *, phase: str = "search"
    ) -> Any: ...  # EvalOutcome: has .scores (per-seed) and .from_cache

    def score(self, cfg: PrecisionConfig, *, phase: str = "search") -> float: ...


class EvaluatorFactory(Protocol):
    """Builds suite evaluators and the arm ledger — M0's only scoring contact.

    masq.api (the composition root) assembles the real/mock implementation; M0 never
    constructs scorers itself (search/eval separation). `machine_id` /
    `gpu_pool` are runner metadata persisted into the run record
    (one-arm-one-machine, AGENTS.md §11.9).
    """

    machine_id: str  # hostname + GPU model; "" -> M0 falls back to hostname
    gpu_pool: list[int] | None

    def make_ledger(self, budget_evals: int) -> LedgerLike:
        """One fresh per-arm ledger with total budget `budget_evals`."""
        ...

    def __call__(
        self,
        seeds: Sequence[int],
        ledger: LedgerLike | None,
        *,
        cache_dir: Path | None,
    ) -> EvaluatorLike:
        """One evaluator bound to `seeds`; `ledger=None` = no charging
        (the probe composition); all evaluators of one arm share
        `cache_dir` so probe points are the search's free samples."""
        ...


class ShareExhausted(RuntimeError):
    """A trajectory spent its search-budget share (per-trajectory stop)."""


class ArmBudgetExhausted(RuntimeError):
    """The arm-level ledger filled while a trajectory still had share left.

    Search-side translation of the eval ledger's exhaustion signal —
    the search package never imports the eval package (search/eval
    separation), so `_ShareLedger.charge` detects the condition via
    `remaining()` and raises this instead of letting the eval-side
    exception cross the package boundary.
    """


class _ShareLedger:
    """Per-trajectory capped view over the arm ledger.

    Every charge delegates to the arm ledger; a charge beyond this
    trajectory's share raises `ShareExhausted` instead. Search evaluators
    and the rejection shell of one trajectory are wired to its share
    ledger, so screening rejections count against the same share and the
    validation reserve is untouchable by construction.
    """

    def __init__(self, ledger: LedgerLike, share: int) -> None:
        self._ledger = ledger
        self.share = share
        self.spent = 0

    def charge(self, phase: str, n: int = 1) -> None:
        """Charge via the arm ledger unless the trajectory share is spent.

        The arm-ledger headroom check comes first in effect order but is
        translated: a full ARM ledger raises `ArmBudgetExhausted` (loud,
        anomalous — e.g. a resumed arm whose restored counts left less
        room than the share assumed), never the eval-side exception.
        Single-threaded, so check-then-charge is atomic.
        """
        if self.spent + n > self.share:
            raise ShareExhausted(
                f"trajectory share exhausted ({self.spent}/{self.share}); "
                f"refusing charge of {n} to {phase!r}"
            )
        if self._ledger.remaining() < n:
            raise ArmBudgetExhausted(
                f"arm ledger exhausted ({self._ledger.total}/"
                f"{self._ledger.budget_evals}); refusing charge of {n} "
                f"to {phase!r}"
            )
        self._ledger.charge(phase, n)
        self.spent += n

    def refund(self, phase: str, n: int = 1) -> None:
        """Undo a pre-charge for a proposal rejected before any GPU ran."""
        self._ledger.refund(phase, n)
        self.spent -= n


@dataclass
class SeedTrajectory:
    """One search-seed trajectory: trials + validation of its finalists."""

    search_seed: int
    trials: list[Trial]
    validation: ValidationResult
    budget_search: int  # this trajectory's share of the search budget


@dataclass
class ArmResult:
    """Everything one arm run produced (record.json mirrors these fields)."""

    config: ArmConfig
    trajectories: list[SeedTrajectory]
    # None when every trajectory was screened out (zero complete trials):
    # a legitimate outcome, recorded as status="screened_out".
    champion: PrecisionConfig | None
    champion_score: float  # NaN when champion is None
    ledger: LedgerLike
    run_dir: Path

    @property
    def budget_ledger(self) -> dict:
        """Total-parity ledger as a dict (probe + screen_rejections +
        search + validate = total <= budget_evals); README quickstart field."""
        return self.ledger.to_dict()


_CHECKPOINT_NAME = "checkpoint.json"
"""Per-attempt crash-resume state, written atomically after every trial and
every completed trajectory (2026-09-16, user ruling: crashes must cost the
retry minutes, not the re-accumulation of the whole ledger). Restoring is
gated on `arm_identity` so a transfusion grabbed from a DIFFERENT arm's run
dir (week_chain's fleet-newest cache lookup) can never import a foreign
ledger — the cache alone is still used in that case (content-keyed scores
are arm-agnostic; ledger counts are not)."""


def _arm_identity(cfg: ArmConfig, tiers: dict[str, list[Tier]] | None = None) -> dict:
    """The fields that make a checkpoint valid for exactly one arm cell."""
    ident = {
        "system": cfg.system,
        "kernel": cfg.kernel,
        "dedup": cfg.dedup,
        "charge_foreign_cache_hits": cfg.charge_foreign_cache_hits,
        "budget_evals": cfg.budget_evals,
        "screen": None,
        "gate_on": cfg.gate_on,
        "rho": cfg.rho,
        "budget_gb": cfg.budget_gb,
        "physical_vram_table": cfg.physical_vram_table,
        "search_seeds": [int(s) for s in cfg.search_seeds],
        "eval_seeds": [int(s) for s in cfg.eval_seeds],
        "n_tasks": cfg.n_tasks,
        "datasets": list(cfg.datasets),
    }
    if tiers is not None:
        # Registry-derived tier menus: a mid-chain registry change (prune
        # tiers registering while a three-tier arm is in flight,
        # 2026-09-18) silently changes the search space — a checkpoint
        # from the other side of that boundary must not resume.
        ident["tiers"] = {slot: list(tiers[slot]) for slot in sorted(tiers)}
    return ident


def _write_checkpoint(
    run_dir: Path,
    *,
    identity: dict,
    ledger: LedgerLike,
    trajectories_done: list,
    current: dict | None,
) -> None:
    """Atomically snapshot arm progress (tmp + rename; trials are small).

    `current` is None between trajectories, else
    {"search_seed", "share_spent", "trials": [trial dicts]}."""
    payload = {
        "arm_identity": identity,
        "ledger_counts": {p: n for p, n in ledger.counts.items()},
        "trajectories_done": [
            {
                "search_seed": t.search_seed,
                "trials": [x.to_dict() for x in t.trials],
                "validation": t.validation.to_dict(),
            }
            for t in trajectories_done
        ],
        "current_trajectory": current,
    }
    tmp = run_dir / f".{_CHECKPOINT_NAME}.tmp"
    tmp.write_text(json.dumps(payload))
    tmp.replace(run_dir / _CHECKPOINT_NAME)


def _load_checkpoint(transfuse_cache: Path, identity: dict) -> dict | None:
    """The checkpoint sitting next to a transfused cache, if it belongs to
    this arm. `transfuse_cache` is <run_dir>/cache/evaluator_cache.json."""
    path = transfuse_cache.parent.parent / _CHECKPOINT_NAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    stored = payload.get("arm_identity")
    if stored is not None and "tiers" not in stored:
        # Legacy checkpoint (written before tier menus joined the identity,
        # 2026-09-18): compare on the legacy fields only.
        identity = {k: v for k, v in identity.items() if k != "tiers"}
    if stored is not None and "dedup" not in stored:
        if identity.get("dedup"):
            # Pre-dedup checkpoint (written before DedupKernel joined the
            # identity, 2026-10-19): its recorded trial stream may contain
            # duplicate proposals, which DedupKernel would suppress on
            # replay — resuming with dedup ON would diverge the stream.
            # Refuse the ledger restore (the cache still transfuses);
            # relaunch with dedup=false to resume such an arm.
            return None
        identity = {k: v for k, v in identity.items() if k != "dedup"}
    if stored != identity:
        return None  # foreign arm's checkpoint: cache yes, ledger no
    return payload


def run_arm(
    cfg: ArmConfig,
    evaluator_factory: EvaluatorFactory,
    *,
    runs_root: str | Path,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    top_k: int = 3,
    new_seeds: Sequence[int] = VALIDATION_SEEDS_DEFAULT,
) -> ArmResult:
    """Run one Rank-MLP search arm and fresh-seed validation.

    The evaluator factory supplies all scoring contacts. The run directory
    contains a checkpoint, cache audit, trajectory record, and validation
    artifacts. The validation reserve is allocated before search starts.
    """
    registry = ModelRegistry.from_yaml(registry_path, system=cfg.system)
    timestamp = datetime.now(timezone.utc)
    run_id = (
        f"{timestamp:%Y%m%dT%H%M%SZ}_{cfg.system}_{cfg.kernel}"
        f"_arm_{uuid.uuid4().hex[:6]}"
    )
    run_dir = Path(runs_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    # Watchdog run-dir disambiguation (2026-12-08): same-second sibling
    # arm launches made detect_run_dir adopt a neighbor's dir (it used to
    # key on the first checkpoint, which can take an hour on a loaded
    # machine). The tag lands within milliseconds of dir creation.
    _arm_tag = os.environ.get("MASQ_ARM_TAG", "").strip()
    if _arm_tag:
        (run_dir / "arm_tag").write_text(_arm_tag + "\n")
    cache_dir = run_dir / "cache"

    # Crash recovery: MASQ_CACHE_TRANSFUSE=<path to an evaluator cache JSON
    # from a crashed attempt of this same arm> pre-seeds the shared cache,
    # so a relaunch only pays for the evaluations the crash lost. The cache
    # is an append-only artifact keyed by content hash (config x seeds x
    # datasets x split) — reusing it is exactly what an in-process resume
    # would do; the filename is the eval side's cache contract and is named
    # here as a plain string (search/eval separation: no import).
    _transfuse = os.environ.get("MASQ_CACHE_TRANSFUSE", "").strip()
    if _transfuse:
        src = Path(_transfuse)
        if not src.is_file():
            raise ConfigError(f"MASQ_CACHE_TRANSFUSE: no such file {src}")
        cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, cache_dir / "evaluator_cache.json")
        # Frozen snapshots are chmod 444 (read-only by contract); copy2
        # preserves that mode and the evaluator's append-only persist
        # would die on PermissionError mid-arm (EXP-163 attempt-1 crash,
        # 2026-12-01). The run-dir working copy must be writable.
        (cache_dir / "evaluator_cache.json").chmod(0o644)

    # EXP-159 split / EXP-160: keys of a FOREIGN arm's transfused cache.
    # Their first hit charges 1 logical evaluation (GPU skipped) when the
    # arm opts in via charge_foreign_cache_hits — warm-starting must not
    # buy extra logical budget. Cleared below when the checkpoint proves
    # the transfusion is this arm's own history (free resume replay).
    foreign_cache_keys: set[str] = set()
    if _transfuse and cfg.charge_foreign_cache_hits:
        foreign_cache_keys = set(
            json.loads((cache_dir / "evaluator_cache.json").read_text())
        )

    ledger = evaluator_factory.make_ledger(cfg.budget_evals)
    created: list[tuple[tuple[int, ...], EvaluatorLike]] = []

    def tracked_factory(
        seeds: Sequence[int], ledger_or_none: LedgerLike | None
    ) -> EvaluatorLike:
        ev = evaluator_factory(seeds, ledger_or_none, cache_dir=cache_dir)
        if foreign_cache_keys:
            setter = getattr(ev, "set_foreign_cache_hits", None)
            if setter is not None:
                setter(set(foreign_cache_keys))
        created.append((tuple(int(s) for s in seeds), ev))
        return ev

    # --- budget partition inputs --------------------------------------------
    n_trajectories = len(cfg.search_seeds)
    if n_trajectories < 1:
        raise ConfigError("at least one search seed is required")
    validate_reserve = top_k * n_trajectories
    full_tiers = {
        slot: list(registry.tiers_of(slot)) for slot in sorted(registry.slots)
    }

    # --- checkpoint restore (crash resume, 2026-09-16) -----------------------
    # The transfusion cache's sibling checkpoint carries the crashed
    # attempt's ledger + trajectories; identity-gated so a foreign arm's
    # checkpoint is never imported (cache still applies).
    identity = _arm_identity(cfg, full_tiers)
    checkpoint = _load_checkpoint(Path(_transfuse), identity) if _transfuse else None
    if checkpoint is not None:
        # Own-arm crash resume (identity match): the transfusion is this
        # arm's own history, so replayed hits stay free — foreign charging
        # only ever applies to a foreign arm's cache.
        foreign_cache_keys.clear()
    restored_trajectories: list[SeedTrajectory] = []
    restored_current: dict | None = None
    if checkpoint is not None:
        from masq.validate import ValidationResult

        counts = {p: int(checkpoint["ledger_counts"].get(p, 0)) for p in ledger.counts}
        # Cap: validation must still be chargeable (reserve untouchable by
        # construction); an over-full restored ledger would crash
        # mid-validation with BudgetExhausted. Reduce phases until the
        # restored total fits — a legit checkpoint never triggers this.
        cap = cfg.budget_evals - validate_reserve
        overflow = sum(counts.values()) - cap
        if overflow > 0:
            for phase in ("search", "probe", "screen_rejections", "validate"):
                take = min(counts[phase], overflow)
                counts[phase] -= take
                overflow -= take
                if overflow <= 0:
                    break
            print(
                f"[checkpoint] restored counts capped to {sum(counts.values())} "
                f"to keep the validation reserve ({cap})"
            )
        for phase, n in counts.items():
            ledger.counts[phase] = n
        for td in checkpoint["trajectories_done"]:
            restored_trajectories.append(
                SeedTrajectory(
                    search_seed=int(td["search_seed"]),
                    trials=[Trial.from_dict(x) for x in td["trials"]],
                    validation=ValidationResult.from_dict(td["validation"]),
                    budget_search=0,  # filled with the share below
                )
            )
        restored_current = checkpoint["current_trajectory"]
        current_seed = (
            None if restored_current is None else restored_current["search_seed"]
        )
        print(
            f"[checkpoint] resumed: {sum(counts.values())} evals charged, "
            f"{len(restored_trajectories)} trajectories done, "
            f"current={current_seed}"
        )

    search_budget = cfg.budget_evals - validate_reserve
    if search_budget < n_trajectories:
        raise ConfigError(
            f"budget_evals={cfg.budget_evals} leaves {search_budget} search "
            f"evaluations for {n_trajectories} trajectories after reserving "
            f"{validate_reserve} finalist evaluations"
        )
    shares = [search_budget // n_trajectories] * n_trajectories
    shares[-1] += search_budget - sum(shares)
    tiers = full_tiers

    # --- M4 gate -------------------------------------------------------------
    gate: GateFn | None = None
    constraint = None  # assignment -> VRAM violation in GB (>0 = infeasible)
    vram_cost = make_vram_cost(registry, cfg.physical_vram_table)
    if cfg.gate_on:
        if cfg.rho is None and cfg.budget_gb is None:
            raise ConfigError("gate_on requires rho or budget_gb in the cell")
        gate = make_gate(
            registry,
            budget_gb=cfg.budget_gb,
            rho=cfg.rho,
            physical_vram_table=cfg.physical_vram_table,
        )
        gate_budget_gb = (
            cfg.budget_gb
            if cfg.budget_gb is not None
            else cfg.rho * uniform_fp_vram_gb(registry)
        )

        def constraint(assignment: dict[str, Tier]) -> float:
            # Candidate generation uses the same memory boundary as the gate.
            return vram_cost(
                PrecisionConfig(f"{run_id}_constraint", dict(assignment))
            ) - gate_budget_gb

    # --- search: one trajectory per search seed ------------------------------
    # Local import: keeps masq.search's package __init__ free of a
    # search<->validate import cycle (validate imports the Trial record).
    from masq.validate import ValidationResult, validate_finalists

    search_seeds = cfg.search_seeds
    trajectories: list[SeedTrajectory] = []
    for traj in restored_trajectories:
        traj.budget_search = shares[list(search_seeds).index(traj.search_seed)]
        trajectories.append(traj)
    done_seeds = {t.search_seed for t in trajectories}

    def _progress_cb(seed: int):
        def cb(trials: list[Trial], share_ledger: "_ShareLedger") -> None:
            _write_checkpoint(
                run_dir,
                identity=identity,
                ledger=ledger,
                trajectories_done=trajectories,
                current={
                    "search_seed": seed,
                    "share_spent": share_ledger.spent,
                    "trials": [t.to_dict() for t in trials],
                },
            )

        return cb

    for search_seed, share in zip(search_seeds, shares):
        if search_seed in done_seeds:
            continue  # restored from the crashed attempt's checkpoint
        kernel: Kernel = build_kernel(
            cfg.kernel, tiers, search_seed, constraint=constraint
        )
        if cfg.kernel.startswith("rank_"):
            # GateAwareKernel is the rejection-sampling backstop for Rank-MLP.
            if gate is None:
                raise ConfigError(
                    f"kernel {cfg.kernel!r} is gate-aware and requires "
                    "gate_on (with rho or budget_gb)"
                )
            kernel = GateAwareKernel(kernel, gate)
        if cfg.dedup:
            kernel = DedupKernel(kernel)
        share_ledger = _ShareLedger(ledger, share)
        pre_trials: list[Trial] = []
        if restored_current is not None and (
            int(restored_current["search_seed"]) == search_seed
        ):
            share_ledger.spent = int(restored_current["share_spent"])
            pre_trials = [Trial.from_dict(x) for x in restored_current["trials"]]
            # The replay re-walks the crashed attempt's exact rejection
            # stream; those rejections were already charged into the
            # restored share_spent, so replay must NOT charge again
            # (2026-09-21: double-charging raised ShareExhausted
            # mid-replay and crash-looped the arm).
            #
            # Skip the re-walk when the restored trajectory already sits
            # at the suggestion cap: the trajectory loop below exits
            # immediately (len(trials) >= suggest_cap), so the kernel is
            # never asked again and its state is irrelevant. Replaying
            # 16k+ accumulated trials takes >1.5 h of CPU with no
            # checkpoint writes — the chain watchdog killed every such
            # attempt mid-replay and the arm could never reach
            # validation (EXP-149 s34 seed 4, 2026-09-29).
            suggest_cap = share * _SUGGESTION_CAP_FACTOR + 100
            if len(pre_trials) >= suggest_cap:
                print(
                    f"[checkpoint] trajectory seed={search_seed} already at "
                    f"suggestion cap ({len(pre_trials)} >= {suggest_cap}); "
                    "skipping kernel-state replay (no more suggests)"
                )
            else:
                for t in pre_trials:
                    replayed = kernel.suggest(pre_trials)
                    if dict(replayed) != dict(t.assignment):
                        raise RuntimeError(
                            "checkpoint replay diverged: kernel suggested "
                            f"{replayed} but the recorded trial was {t.assignment}"
                        )
                    kernel.tell(t)
            restored_current = None  # consumed
        trials = _run_trajectory(
            cfg,
            kernel,
            tracked_factory(cfg.eval_seeds, share_ledger),
            share_ledger,
            gate,
            registry,
            tiers=tiers,
            run_id=run_id,
            search_seed=search_seed,
            initial_trials=pre_trials,
            on_progress=_progress_cb(search_seed),
        )
        if any(t.status == "complete" for t in trials):
            validation = validate_finalists(
                trials,
                lambda seeds: tracked_factory(seeds, ledger),
                registry=registry,
                eval_seeds_used=cfg.eval_seeds,
                top_k=top_k,
                new_seeds=new_seeds,
                ledger=ledger,
                vram_cost=vram_cost,
            )
        else:
            # Zero complete trials: a soft-screen rejection storm or a
            # fully gated-out space burned the whole share. A legitimate
            # outcome (the beta verdict EXP-143 measures), recorded as
            # screened_out — NOT a crash (2026-09-21 fix: this path used
            # to raise ConfigError and burn all chain attempts).
            print(
                f"[screen] trajectory seed={search_seed} produced no "
                f"complete trials ({len(trials)} proposals); screened_out"
            )
            validation = ValidationResult.empty(
                new_seeds,
                eval_seeds_used=cfg.eval_seeds,
                top_k=top_k,
                reason=(
                    "no complete trials: trajectory share exhausted by "
                    "screening rejections / gate vetoes"
                ),
            )
        trajectories.append(
            SeedTrajectory(
                search_seed=search_seed,
                trials=trials,
                validation=validation,
                budget_search=share,
            )
        )
        _write_checkpoint(
            run_dir,
            identity=identity,
            ledger=ledger,
            trajectories_done=trajectories,
            current=None,  # between trajectories
        )

    champion_traj: SeedTrajectory | None = None
    for traj in trajectories:
        if traj.validation.champion is None:
            continue  # screened-out trajectory: no champion to compare
        if champion_traj is None or (
            traj.validation.champion_score > champion_traj.validation.champion_score
        ):
            champion_traj = traj
    champion = None if champion_traj is None else champion_traj.validation.champion
    champion_score = (
        float("nan")
        if champion_traj is None
        else champion_traj.validation.champion_score
    )
    if champion is None:
        print(
            f"[screen] arm screened out: all {len(trajectories)} "
            "trajectories produced zero complete trials"
        )

    # --- run record v2 (ARCHITECTURE.md §5) -----------------------------------
    machine_id = (
        cfg.machine_id
        or getattr(evaluator_factory, "machine_id", "")
        or _default_machine_id()
    )
    gpu_pool = getattr(evaluator_factory, "gpu_pool", None)
    _write_record(
        run_dir,
        run_id=run_id,
        timestamp=timestamp,
        cfg=cfg,
        ledger=ledger,
        machine_id=machine_id,
        gpu_pool=gpu_pool,
        trajectories=trajectories,
        champion=champion,
        champion_score=champion_score,
        full_tiers=full_tiers,
        tiers=tiers,
        top_k=top_k,
        new_seeds=new_seeds,
    )
    cache_events = [
        {"evaluator_seeds": list(seeds), **event}
        for seeds, ev in created
        for event in ev.cache_events
    ]
    (run_dir / "cache_events.json").write_text(json.dumps(cache_events, indent=2))
    for traj in trajectories:
        traj.validation.to_json(
            run_dir / "validation" / f"search_seed_{traj.search_seed}.json"
        )
    (run_dir / "validation.json").write_text(
        json.dumps(
            {
                "arm_champion": _config_ref(champion),
                "arm_champion_score": _json_score(champion_score),
                "trajectories": [
                    {
                        "search_seed": t.search_seed,
                        "status": (
                            "ok"
                            if t.validation.champion is not None
                            else "screened_out"
                        ),
                        "champion": _config_ref(t.validation.champion),
                        "champion_score": _json_score(t.validation.champion_score),
                        "rank_flips": t.validation.rank_flips,
                        "file": f"validation/search_seed_{t.search_seed}.json",
                    }
                    for t in trajectories
                ],
            },
            indent=2,
        )
    )

    return ArmResult(
        config=cfg,
        trajectories=trajectories,
        champion=champion,
        champion_score=champion_score,
        ledger=ledger,
        run_dir=run_dir,
    )


def _run_trajectory(
    cfg: ArmConfig,
    kernel: Kernel,
    evaluator: EvaluatorLike,
    share_ledger: _ShareLedger,
    gate: GateFn | None,
    registry: ModelRegistry,
    *,
    tiers: dict[str, list[Tier]],
    run_id: str,
    search_seed: int,
    initial_trials: list[Trial] | None = None,
    on_progress=None,
) -> list[Trial]:
    """One search trajectory: suggest -> validate -> gate -> score -> tell.

    Runs until the trajectory's budget share is spent, proposals are
    exhausted, or the safety cap is hit. Gate vetoes cost zero evaluations.
    `initial_trials` carries a checkpoint-restored trajectory prefix
    (already told to the kernel by the caller); `on_progress(trials,
    share_ledger)` fires after every appended trial (checkpoint hook).
    """
    trials: list[Trial] = list(initial_trials or [])
    share = share_ledger.share
    suggest_cap = share * _SUGGESTION_CAP_FACTOR + 100
    while share_ledger.spent < share and len(trials) < suggest_cap:
        try:
            assignment = kernel.suggest(trials)
        except ShareExhausted:
            break  # screening rejections spent the share mid-suggest
        except ProposalsExhausted:
            # DedupKernel convergence (KDE collapse: no unseen proposals
            # left). Normal termination, same rank as grid exhaustion —
            # keep the trials; validation proceeds as usual.
            print(
                f"[dedup] kernel proposals exhausted "
                f"(search_seed={search_seed}); trajectory converged"
            )
            break
        cfg_obj = PrecisionConfig(
            f"{run_id}_s{search_seed}_t{len(trials)}", dict(assignment)
        )
        validate_config(cfg_obj, registry=registry)
        if gate is not None and not gate(cfg_obj):
            trial = Trial(
                trial_id=len(trials),
                assignment=dict(assignment),
                cfg=cfg_obj,
                score=None,
                status="rejected",
                budget_charged=0,
            )
            kernel.tell(trial)
            trials.append(trial)
            if on_progress is not None:
                on_progress(trials, share_ledger)
            continue
        charged_before = share_ledger.spent
        try:
            score = evaluator.score(cfg_obj, phase="search")
        except ShareExhausted:
            break  # the charge itself would exceed the share; nothing spent
        except ArmBudgetExhausted:
            # Arm-level ledger full mid-trajectory (e.g. a resumed arm whose
            # restored counts left less room than the share assumed). End
            # the search gracefully and keep the trials — validation still
            # has its reserve. Loud in the log, never a silent truncation.
            print(
                f"[budget] arm ledger exhausted mid-trajectory "
                f"(search_seed={search_seed}); ending search early"
            )
            break
        except RuntimeError as exc:
            if "configuration infeasible" not in str(exc):
                raise
            unrun = share_ledger.spent - charged_before
            if unrun > 0:
                share_ledger.refund("search", unrun)
            print(
                f"[gate] deployment-infeasible proposal vetoed "
                f"(search_seed={search_seed}, trial={len(trials)}): {exc}"
            )
            trial = Trial(
                trial_id=len(trials),
                assignment=dict(assignment),
                cfg=cfg_obj,
                score=None,
                status="rejected",
                budget_charged=0,
            )
            kernel.tell(trial)
            trials.append(trial)
            if on_progress is not None:
                on_progress(trials, share_ledger)
            continue
        trial = Trial(
            trial_id=len(trials),
            assignment=dict(assignment),
            cfg=cfg_obj,
            score=score,
            status="complete",
            budget_charged=share_ledger.spent - charged_before,
        )
        kernel.tell(trial)
        trials.append(trial)
        if on_progress is not None:
            on_progress(trials, share_ledger)
    return trials


def _config_ref(cfg: PrecisionConfig | None) -> dict | None:
    if cfg is None:
        return None  # screened-out trajectory / arm: no champion
    return {
        "name": cfg.name,
        "config_hash": cfg.config_hash(),
        "assignments": dict(cfg.assignments),
    }


def _json_score(score: float) -> float | None:
    """NaN (screened-out) has no JSON literal — serialize as null."""
    return None if math.isnan(score) else score


def _write_record(
    run_dir: Path,
    *,
    run_id: str,
    timestamp: datetime,
    cfg: ArmConfig,
    ledger: LedgerLike,
    machine_id: str,
    gpu_pool: list[int] | None,
    trajectories: list[SeedTrajectory],
    champion: PrecisionConfig | None,
    champion_score: float,
    full_tiers: dict[str, list[Tier]],
    tiers: dict[str, list[Tier]],
    top_k: int,
    new_seeds: Sequence[int],
) -> None:
    """record.json: run record v2 (v2 fields + framework_version,
    budget_ledger, heldout_split, machine_id, gpu_pool, screen settings).
    `budget_consumed` is the evaluation count (total-parity units).
    A screened-out arm records champion null / champion_score null and
    status "screened_out" (2026-09-21)."""
    record = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "framework_version": "v3",
        "status": "ok" if champion is not None else "screened_out",
        "system": cfg.system,
        "kernel": cfg.kernel,
        "dedup": cfg.dedup,
        "charge_foreign_cache_hits": cfg.charge_foreign_cache_hits,
        "screen": None,
        "gate_on": cfg.gate_on,
        "rho": cfg.rho,
        "budget_gb": cfg.budget_gb,
        "physical_vram_table": cfg.physical_vram_table,
        "budget_evals": cfg.budget_evals,
        "budget_consumed": ledger.total,
        "budget_ledger": ledger.to_dict(),
        "search_seeds": [int(s) for s in cfg.search_seeds],
        "eval_seeds": [int(s) for s in cfg.eval_seeds],
        "validation_seeds": [int(s) for s in new_seeds],
        "top_k": top_k,
        "n_tasks": cfg.n_tasks,
        "datasets": list(cfg.datasets),
        "heldout_split": {
            "name": cfg.heldout_split.name if cfg.heldout_split else None,
            "status": cfg.heldout_split.status if cfg.heldout_split else None,
        },
        "machine_id": machine_id,
        "gpu_pool": gpu_pool,
        "space_sizes": {
            "full": math.prod(len(m) for m in full_tiers.values()),
            "searched": math.prod(len(m) for m in tiers.values()),
        },
        "champion": _config_ref(champion),
        "champion_score": _json_score(champion_score),
        "trajectories": [
            {
                "search_seed": t.search_seed,
                "budget_search": t.budget_search,
                "n_trials": len(t.trials),
                "n_complete": sum(1 for tr in t.trials if tr.status == "complete"),
                "n_rejected": sum(1 for tr in t.trials if tr.status == "rejected"),
                "status": (
                    "ok" if t.validation.champion is not None else "screened_out"
                ),
                "champion": _config_ref(t.validation.champion),
                "champion_score": _json_score(t.validation.champion_score),
                "rank_flips": t.validation.rank_flips,
            }
            for t in trajectories
        ],
        "git_commit": _git_commit(),
        "timestamp": timestamp.isoformat(),
    }
    (run_dir / "record.json").write_text(json.dumps(record, indent=2))


def _default_machine_id() -> str:
    """hostname + GPU model (one-arm-one-machine, AGENTS.md §11.9)."""
    host = socket.gethostname()
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        names = sorted(
            {line.strip() for line in out.stdout.splitlines() if line.strip()}
        )
        gpu = ",".join(names) if names else "unknown-gpu"
    except Exception:
        gpu = "unknown-gpu"
    return f"{host}/{gpu}"


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"
