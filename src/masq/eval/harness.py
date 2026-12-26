"""Evaluation harness and self-describing run records.

`evaluate()` is the single scoring entry point (ARCHITECTURE.md §3.5).
Every call writes an append-only run record per §5 — fields may be added,
never renamed or removed. `budget_consumed` is mandatory: the
search-efficiency curve is built from it.

Split discipline (AGENTS.md §11.1): `masq.search` never imports this
module — scoring enters the search loop only as an injected eval_fn
closing over `split="search"`. Only Stage-3 validation may pass
`split="test"`. `split="test_v2"` is accepted exclusively for Stage-3
final evaluation (0903 §4.5⑥); callers must assert untouched status for
the first touch or authorize a subsequent touch with a public declaration.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from masq.agents.orchestrator import derive_seed
from masq.eval.datasets import dataset_version_of, load_tasks
from masq.eval.scorers import answers_match
from masq.models import (
    PrecisionConfig,
    estimate_slot_vram_gb,
    expected_answer,
    validate_config,
)
from masq.models.registry import DEFAULT_REGISTRY_PATH, ModelRegistry
from masq.models.serving import acquire_cluster
from masq.pipeline import PipelineResult, run_task

DEFAULT_RUNS_ROOT = Path(__file__).parents[3] / "experiments" / "runs"

Split = Literal["search", "test", "test_v2"]
Mode = Literal["component", "e2e"]


@dataclass
class RunRecord:
    """One evaluation's self-describing record (ARCHITECTURE.md §5)."""

    run_id: str
    run_dir: Path
    config_hash: str
    config_name: str
    assignments: dict[str, str]
    settings: dict  # kernel + prior/scheduler/gate settings, if any
    seeds: list[int]
    split: str
    mode: str
    n_tasks: int
    dataset_version: str
    budget_consumed: float
    metrics: dict
    git_commit: str
    timestamp: str
    hardware: str
    system: str = ""
    dataset: str = ""
    extra: dict = field(default_factory=dict)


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


def _hardware_id(mock: bool) -> str:
    if mock:
        return "mock-cpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        names = sorted(set(out.stdout.split()))
        return ",".join(names) if names else "unknown"
    except Exception:
        return "unknown"


def _run_one_e2e(
    cfg: PrecisionConfig, task, seed: int, system, registry_path, mock: bool
) -> tuple[int, str, PipelineResult, bool]:
    """One (seed, task) e2e run plus its success flag — the unit of work
    for both the serial and the concurrent scheduler."""
    sink: list[tuple[str, float, int]] | None = None if mock else []
    result = run_task(
        cfg,
        task,
        system=system,
        seed=seed,
        registry_path=registry_path,
        mock=mock,
        stats_sink=sink,
    )
    if mock:
        trace = result.trace
        ok = all(
            trace.outputs[slot]
            == expected_answer(trace.prompts[slot], derive_seed(seed, slot))
            for slot in trace.outputs
        )
    else:
        ok = answers_match(result.final_answer, task.answer)
    return seed, task.id, result, ok


def _score_e2e(
    cfg: PrecisionConfig,
    tasks,
    seeds,
    system,
    registry_path,
    mock,
    n_workers: int = 1,
) -> tuple[list[float], list[tuple[int, str, PipelineResult]]]:
    """E2E success per seed: hash convention (mock) or gold exact-match
    (real, `masq.eval.scorers`).

    Real mode with `n_workers > 1` runs tasks of one seed concurrently;
    the vLLM servers batch internally, so wall-clock per seed drops
    roughly by the worker count. Results are reassembled in task order,
    so traces and scores are identical to the serial schedule.
    """
    per_seed: list[float] = []
    runs: list[tuple[int, str, PipelineResult]] = []
    for seed in seeds:
        if mock or n_workers <= 1:
            results = [
                _run_one_e2e(cfg, task, seed, system, registry_path, mock)
                for task in tasks
            ]
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                results = list(
                    pool.map(
                        lambda t: _run_one_e2e(  # noqa: E731
                            cfg, t, seed, system, registry_path, mock
                        ),
                        tasks,
                    )
                )
        per_seed.append(sum(ok for _, _, _, ok in results) / len(tasks))
        runs.extend((seed_, task_id, result) for seed_, task_id, result, _ in results)
    return per_seed, runs


def _score_component(
    cfg: PrecisionConfig, tasks, seeds, registry, mock, n_workers: int = 1
) -> tuple[list[float], dict[str, float], list[dict]]:
    """Standalone per-slot accuracy (no pipeline run — the cheap tier).

    Units of work are (slot, seed, task); `n_workers > 1` parallelizes
    them (the vLLM servers batch internally). Output order is preserved
    either way, so scores are identical to the serial schedule.
    """
    units = [
        (slot, seed, task)
        for slot in sorted(cfg.assignments)
        for seed in seeds
        for task in tasks
    ]

    def work(unit) -> tuple[str, dict, int]:
        slot, seed, task = unit
        model = registry.load(slot, cfg.assignments[slot], mock=mock)
        out = model.generate(task.prompt, seed=derive_seed(seed, slot))
        ok = (
            int(out == expected_answer(task.prompt, derive_seed(seed, slot)))
            if mock
            else int(answers_match(out, task.answer))
        )
        return (
            slot,
            {
                "slot": slot,
                "seed": seed,
                "task_id": task.id,
                "output": out,
            },
            ok,
        )

    if n_workers <= 1:
        results = [work(u) for u in units]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(work, units))

    n = len(seeds) * len(tasks)
    per_slot_correct = {s: 0 for s in cfg.assignments}
    outputs = []
    for slot, record, ok in results:
        per_slot_correct[slot] += ok
        outputs.append(record)
    per_slot = {s: c / n for s, c in per_slot_correct.items()}
    overall = sum(per_slot.values()) / len(per_slot)
    return [overall], per_slot, outputs


def evaluate(
    cfg: PrecisionConfig,
    *,
    split: Split,
    mode: Mode,
    n_tasks: int | None,
    seeds: list[int],
    system: str,
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    mock: bool = True,
    dataset: str = "synthetic",
    n_gpus: int = 2,
    n_workers: int = 1,
    gpu_pool: list[int] | None = None,
    settings: dict | None = None,
    runs_root: str | Path = DEFAULT_RUNS_ROOT,
) -> RunRecord:
    """Evaluate a config and write its self-describing run record.

    The config is validated against the system registry (slot set and
    per-slot tier sets) before any evaluation (AGENTS.md §5). Aggregates
    over seeds (mean ± std).
    `dataset` selects the registered task set (default: the mock fixture).
    `n_gpus` bounds the resident ServingCluster in real mode (mock ignores
    it); repeated real-mode calls reuse that cluster, restarting only
    slots whose precision changed. `n_workers` sets task-level
    concurrency for real-mode e2e scoring (mock stays serial).
    `gpu_pool` restricts candidate GPUs (default: $MASQ_GPU_POOL, else
    all) so parallel experiment arms never contend for the same cards.
    """
    if split not in ("search", "test", "test_v2"):
        raise ValueError(f"split must be 'search', 'test' or 'test_v2', got {split!r}")
    if mode not in ("component", "e2e"):
        raise ValueError(f"mode must be 'component' or 'e2e', got {mode!r}")
    if not seeds:
        raise ValueError("at least one seed is required")

    registry = ModelRegistry.from_yaml(registry_path, system=system)
    validate_config(cfg, registry=registry)

    tasks = load_tasks(split, n_tasks, dataset=dataset)
    dataset_version = dataset_version_of(dataset)
    # v3 accounting (ARCHITECTURE.md §7): one evaluate() call = one
    # evaluation, regardless of mode or task subset. Wiring the per-arm
    # BudgetLedger is the M5 Evaluator's job (TASK-107).
    budget = 1.0

    traces_dir_files: dict[str, dict] = {}
    resources: dict = {}
    # Real mode: all slots served resident for the whole evaluation (D4
    # deployment semantics), via the process-wide resident cluster — only
    # share groups affected by a precision change since the previous
    # evaluate() are restarted. Mock mode: no cluster at all.
    cluster = None
    if not mock:
        # Native Birkhoff/HF tiers run the whole configuration through
        # LocalHFCluster; birkhoff-vllm and standard tiers use ServingCluster.
        kernels = {
            (registry.spec(slot).tier_source or {}).get(tier)
            for slot, tier in cfg.assignments.items()
        }
        if any(
            source is not None and source.kernel in ("birkhoff", "hf")
            for source in kernels
        ):
            from masq.models.serving_local import acquire_local_cluster

            cluster = acquire_local_cluster(
                registry, cfg, n_gpus=n_gpus, gpu_pool=gpu_pool
            )
        else:
            cluster = acquire_cluster(
                registry, cfg, n_gpus=n_gpus, gpu_pool=gpu_pool
            )
    if mode == "e2e":
        per_seed, runs = _score_e2e(
            cfg,
            tasks,
            seeds,
            system,
            registry_path,
            mock,
            n_workers=n_workers,
        )
        metrics = {"per_seed": per_seed}
        for seed, task_id, result in runs:
            traces_dir_files[f"seed{seed}_{task_id}"] = result.trace.to_dict()
        if runs:
            first = runs[0][2]
            # Per-agent VRAM is estimator currency in both mock and real
            # mode (VLLMModel.vram_gb is never overwritten by measurement);
            # physical group-level residency goes to physical_vram_gb below.
            resources = {
                "per_agent_vram_gb": {r.slot: r.vram_gb for r in first.resources},
                "total_vram_gb": first.total_vram_gb,
                "e2e_latency_ms": statistics.mean(r.e2e_latency_ms for _, _, r in runs),
                "throughput_toks": statistics.mean(
                    r.throughput_toks for _, _, r in runs
                ),
                "simulated": mock,
            }
    else:
        per_seed, per_slot, outputs = _score_component(
            cfg, tasks, seeds, registry, mock, n_workers=n_workers
        )
        metrics = {"per_seed": per_seed, "per_slot": per_slot}
        traces_dir_files["component_outputs"] = {"outputs": outputs}
        # VRAM accounting currency = per-slot estimator sum, as if no
        # server were shared — physical sharing (same base + precision on
        # one vLLM server) is a deployment detail and must not change the
        # metric. The group-level physical measurement is recorded
        # separately as physical_vram_gb below. (Records before
        # 2026-09-07 carry real-mode per-server MEASURED values here.)
        per_agent_vram = {
            slot: estimate_slot_vram_gb(
                registry.spec(slot).params_b, cfg.assignments[slot]
            )
            for slot in cfg.assignments
        }
        resources = {
            "per_agent_vram_gb": per_agent_vram,
            "total_vram_gb": sum(per_agent_vram.values()),
            "simulated": mock,
        }
    if cluster is not None:
        resources["gpu_placement"] = dict(cluster.placement)
        resources["physical_vram_gb"] = cluster.physical_vram_gb
        resources["sharing_groups"] = cluster.sharing_groups
        # LocalHFCluster additionally exposes the actual running level
        # (post-warmup residency + observed peak, nvidia-smi process
        # sampling); vLLM clusters carry their own measurement path.
        runtime_vram = getattr(cluster, "runtime_vram_gb", None)
        if callable(runtime_vram):
            resources["runtime_vram_gb"] = runtime_vram()

    metrics["score_mean"] = statistics.mean(per_seed)
    metrics["score_std"] = statistics.stdev(per_seed) if len(per_seed) > 1 else 0.0

    timestamp = datetime.now(timezone.utc)
    run_id = f"{timestamp:%Y%m%dT%H%M%SZ}_{cfg.config_hash()}_{uuid.uuid4().hex[:6]}"
    record = RunRecord(
        run_id=run_id,
        run_dir=Path(runs_root) / run_id,
        config_hash=cfg.config_hash(),
        config_name=cfg.name,
        assignments=dict(cfg.assignments),
        settings=settings or {},
        seeds=list(seeds),
        split=split,
        mode=mode,
        n_tasks=len(tasks),
        dataset_version=dataset_version,
        budget_consumed=budget,
        metrics=metrics,
        git_commit=_git_commit(),
        timestamp=timestamp.isoformat(),
        hardware=_hardware_id(mock),
        system=system,
        dataset=dataset,
        extra={} if cluster is None else {"gpu_pool": cluster.gpu_pool},
    )

    record.run_dir.mkdir(parents=True, exist_ok=False)
    trace_dir = record.run_dir / "trace"
    trace_dir.mkdir()
    for name, payload in traces_dir_files.items():
        (trace_dir / f"{name}.json").write_text(json.dumps(payload, indent=2))
    (record.run_dir / "resources.json").write_text(json.dumps(resources, indent=2))
    record_dict = asdict(record)
    record_dict["run_dir"] = str(record.run_dir)
    (record.run_dir / "record.json").write_text(json.dumps(record_dict, indent=2))
    return record
