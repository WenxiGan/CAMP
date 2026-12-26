"""Public API facade (ARCHITECTURE.md §3.7) — the composition root.

One experiment YAML = one arm = one matrix cell. `run_arm` assembles the
evaluator factory (mock or real) around the M0 main loop and returns the
`ArmResult`; this module is the single place allowed to import BOTH
`masq.search` and `masq.eval`; the search loop itself never touches the
eval package.

    import masq
    result = masq.run_arm("configs/experiments/mock_demo.yaml")

Mock mode is the default (zero GPU, mock models); real mode requires an
explicit GPU pool.
"""

from __future__ import annotations

import socket
import subprocess
from collections.abc import Sequence
from pathlib import Path

from masq.eval import BudgetLedger, Evaluator
from masq.eval.harness import DEFAULT_RUNS_ROOT
from masq.models import ConfigError
from masq.models.registry import DEFAULT_REGISTRY_PATH
from masq.search.arm_config import ArmConfig
from masq.search.loop import VALIDATION_SEEDS_DEFAULT, ArmResult
from masq.search.loop import run_arm as _run_arm_loop

__all__ = ["DEFAULT_RUNS_ROOT", "SuiteEvaluatorFactory", "run_arm"]


class SuiteEvaluatorFactory:
    """EvaluatorFactory over the M5 Evaluator (search/eval separation).

    Static knobs (system, datasets, mock mode, GPU pool, harness runs
    root) are captured at construction; the M0 loop supplies per-call
    seeds, the ledger wiring, and the shared cache dir.
    """

    def __init__(
        self,
        cfg: ArmConfig,
        *,
        mock: bool,
        gpu_pool: list[int] | None,
        n_gpus: int,
        n_workers: int,
        harness_runs_root: Path,
    ) -> None:
        self._cfg = cfg
        self._mock = mock
        self._n_gpus = n_gpus
        self._n_workers = n_workers
        self._harness_runs_root = harness_runs_root
        self.machine_id = _machine_id(mock)
        self.gpu_pool = gpu_pool

    def make_ledger(self, budget_evals: int) -> BudgetLedger:
        """One fresh per-arm total-parity ledger."""
        return BudgetLedger(budget_evals)

    def __call__(
        self,
        seeds: Sequence[int],
        ledger: BudgetLedger | None,
        *,
        cache_dir: Path | None,
    ) -> Evaluator:
        """One evaluator bound to `seeds`; `ledger=None` = the probe
        composition (no charging); all evaluators of one arm share
        `cache_dir`. The arm's `registry_path` override (EXP-159) applies
        to every evaluator, so search and validation see one registry."""
        return Evaluator(
            split="search",  # dev split only; the held-out red line
            seeds=seeds,
            n_tasks=self._cfg.n_tasks,
            datasets=self._cfg.datasets,
            system=self._cfg.system,
            registry_path=self._cfg.registry_path or DEFAULT_REGISTRY_PATH,
            mock=self._mock,
            ledger=ledger,
            cache_dir=cache_dir,
            n_gpus=self._n_gpus,
            n_workers=self._n_workers,
            gpu_pool=self.gpu_pool,
            runs_root=self._harness_runs_root,
        )


def run_arm(
    config: str | Path | ArmConfig,
    *,
    mock: bool = True,
    gpu_pool: list[int] | None = None,
    n_gpus: int | None = None,
    n_workers: int = 1,
    runs_root: str | Path = DEFAULT_RUNS_ROOT,
) -> ArmResult:
    """Run one experiment arm end to end (gated search -> fresh-seed
    validation) from one experiment cell YAML or a ready `ArmConfig`.

    `mock=True` (default) runs the full pipeline with mock models at zero
    GPU cost; `mock=False` (real models) requires an explicit `gpu_pool`
    and raises ConfigError without one. `n_gpus` defaults to the pool size
    (or 2 in mock mode). The run record v2 lands under
    `<runs_root>/<run_id>/`; the returned `ArmResult` carries the champion
    (`result.champion.assignments`, `result.champion_score`) and the
    total-parity ledger (`result.budget_ledger`). A fully screened-out arm
    (no complete trials) is a legitimate outcome: `result.champion` is
    None then, not an exception.
    """
    if not mock and gpu_pool is None:
        raise ConfigError(
            "real mode (mock=False) requires an explicit gpu_pool, "
            "e.g. run_arm(cfg, mock=False, gpu_pool=[0, 1])"
        )
    cfg = config if isinstance(config, ArmConfig) else ArmConfig.from_yaml(config)
    pool = [int(g) for g in gpu_pool] if gpu_pool is not None else None
    n_resident = n_gpus or (len(pool) if pool else 2)
    factory = SuiteEvaluatorFactory(
        cfg,
        mock=mock,
        gpu_pool=pool,
        n_gpus=n_resident,
        n_workers=n_workers,
        harness_runs_root=Path(runs_root),
    )
    return _run_arm_loop(
        cfg,
        factory,
        runs_root=runs_root,
        registry_path=cfg.registry_path or DEFAULT_REGISTRY_PATH,
        new_seeds=(
            cfg.validation_seeds
            if cfg.validation_seeds is not None
            else VALIDATION_SEEDS_DEFAULT
        ),
    )


def _machine_id(mock: bool) -> str:
    """hostname + GPU model (one-arm-one-machine, AGENTS.md §11.9)."""
    host = socket.gethostname()
    if mock:
        return f"{host}/mock-cpu"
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
