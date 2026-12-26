#!/usr/bin/env python
"""Stage-3 final evaluation on a held-out split, with audited touch history.

Implements 0903 §4.5⑥: evaluates frozen finalist configs on the FULL
test_v2 split (n_tasks=None, 200 tasks over gsm8k+arithchain) with fresh
eval seeds, then records `touched:<date>:<run_id>` — results on disk first,
status last, so a crash mid-run never burns the touch.

Discipline:
- the first touch requires `heldout_status("test_v2") == "untouched"`;
- a subsequent touch requires both a public declaration file and the exact
  expected prior status; the first-touch status is preserved and subsequent
  touches are appended to `touch_history`;
- idempotent resume: configs with a finished block in
  `<out>/final_results.json` are skipped (never re-evaluated);
- no cache, no ledger — one deliberate pass, records land under
  `--runs-root` (default experiments/runs/) like every other run;
- scorer-audit sample (0903 §4.5⑥ clause): per config, up to 20 trace
  references are copied into `<out>/scorer_audit.json` for manual
  spot-checking before the report is written.

Usage:
    python scripts/run_final_eval.py \
        --finalists configs/heldout_finalists.json \
        --gpus 1,7 --out runs/final_test_v2
    python scripts/run_final_eval.py --finalists <json> --mock --out <dir>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from masq.eval.datasets import (  # noqa: E402
    DEFAULT_HELDOUT_STATUS_PATH,
    heldout_status,
)
from masq.eval.harness import DEFAULT_RUNS_ROOT, evaluate  # noqa: E402
from masq.models import PrecisionConfig, validate_config  # noqa: E402
from masq.models.registry import DEFAULT_REGISTRY_PATH, ModelRegistry  # noqa: E402

AUDIT_SAMPLE_PER_CONFIG = 20


def assert_untouched(
    split: str, *, status_path: str | Path = DEFAULT_HELDOUT_STATUS_PATH
) -> None:
    """Refuse to run unless the held-out split is still untouched."""
    status = heldout_status(split, status_path=status_path)
    if status != "untouched":
        raise RuntimeError(
            f"held-out split {split!r} is not untouched ({status!r}); "
            "the single touch has already been spent — aborting"
        )


def assert_second_touch(
    split: str,
    *,
    declaration_path: str | Path | None,
    expected_status: str | None,
    status_path: str | Path = DEFAULT_HELDOUT_STATUS_PATH,
) -> None:
    """Require an explicit declaration and an exact prior-status match."""
    if not declaration_path or not expected_status:
        raise RuntimeError(
            "a second touch requires both --second-touch-declaration and "
            "--expected-heldout-status"
        )
    status = heldout_status(split, status_path=status_path)
    if status == "untouched":
        raise RuntimeError(
            f"held-out split {split!r} is untouched; omit second-touch flags "
            "for its first evaluation"
        )
    if status != expected_status:
        raise RuntimeError(
            f"held-out status mismatch for {split!r}: expected "
            f"{expected_status!r}, found {status!r}"
        )
    declaration = Path(declaration_path)
    if not declaration.is_file() or not declaration.read_text().strip():
        raise RuntimeError(f"empty or missing public declaration: {declaration}")


def flip_status(
    split: str,
    run_id: str,
    *,
    status_path: str | Path = DEFAULT_HELDOUT_STATUS_PATH,
) -> str:
    """Record a touch while preserving the first-touch status as history."""
    path = Path(status_path)
    raw = yaml.safe_load(path.read_text()) or {}
    entry = raw.setdefault("splits", {}).setdefault(split, {})
    previous = str(entry.get("status", ""))
    stamp = f"touched:{datetime.now(timezone.utc):%Y-%m-%d}:{run_id}"
    if previous in ("", "untouched"):
        entry["status"] = stamp
    else:
        history = entry.setdefault("touch_history", [])
        if stamp not in history:
            history.append(stamp)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
    return stamp


def load_finalists(path: str | Path) -> dict[str, dict[str, str]]:
    """Parse the finalists JSON: {name: {slot: tier, ...}, ...}."""
    raw = json.loads(Path(path).read_text())
    configs = raw.get("configs", raw)
    if not isinstance(configs, dict) or not configs:
        raise ValueError(f"{path}: expected a non-empty mapping of configs")
    out: dict[str, dict[str, str]] = {}
    for name, assignments in configs.items():
        if not isinstance(assignments, dict) or not assignments:
            raise ValueError(f"{path}: config {name!r} has empty assignments")
        out[str(name)] = {str(k): str(v) for k, v in assignments.items()}
    return out


def suite_from_per_dataset(
    per_dataset: dict[str, list[float]], seeds: tuple[int, ...]
) -> tuple[float, ...]:
    """Per-seed suite means across datasets (same pairing as M5)."""
    if not per_dataset:
        raise ValueError("no datasets to aggregate")
    return tuple(
        statistics.mean(per_dataset[d][i] for d in per_dataset)
        for i in range(len(seeds))
    )


def _audit_sample(config: str, run_ids: list[str], runs_root: Path) -> list[dict]:
    """Up to AUDIT_SAMPLE_PER_CONFIG trace references for manual audit."""
    refs: list[dict] = []
    for run_id in run_ids:
        trace_dir = runs_root / run_id / "trace"
        for trace_file in sorted(trace_dir.glob("seed*_*.json")):
            refs.append(
                {
                    "config": config,
                    "run_id": run_id,
                    "trace_file": str(trace_file),
                }
            )
            if len(refs) >= AUDIT_SAMPLE_PER_CONFIG:
                return refs
    return refs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalists", required=True, help="finalists JSON")
    parser.add_argument("--system", default="target10")
    parser.add_argument("--split", default="test_v2")
    parser.add_argument("--seeds", default="201,202,203,204,205")
    parser.add_argument("--datasets", default="gsm8k,arithchain")
    parser.add_argument("--mock", action="store_true", help="zero-GPU mock mode")
    parser.add_argument("--gpus", default=None, help="comma-separated GPU pool")
    parser.add_argument("--n-gpus", type=int, default=None)
    parser.add_argument("--n-workers", type=int, default=8)
    parser.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument(
        "--registry-path",
        default=str(DEFAULT_REGISTRY_PATH),
        help="model registry YAML (default: production registry)",
    )
    parser.add_argument("--out", required=True, help="output dir")
    parser.add_argument(
        "--status-path",
        default=str(DEFAULT_HELDOUT_STATUS_PATH),
        help="heldout status YAML (tests override with a tmp copy)",
    )
    parser.add_argument(
        "--second-touch-declaration",
        default=None,
        help="public declaration required for an already-touched split",
    )
    parser.add_argument(
        "--expected-heldout-status",
        default=None,
        help="exact prior status required with --second-touch-declaration",
    )
    args = parser.parse_args()

    if not args.mock and args.gpus is None:
        parser.error("pass --mock (zero-GPU) or --gpus 1,7 (real mode)")

    seeds = tuple(int(s) for s in args.seeds.split(","))
    datasets = tuple(d.strip() for d in args.datasets.split(","))
    gpu_pool = [int(g) for g in args.gpus.split(",")] if args.gpus is not None else None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_root = Path(args.runs_root)

    if args.second_touch_declaration or args.expected_heldout_status:
        assert_second_touch(
            args.split,
            declaration_path=args.second_touch_declaration,
            expected_status=args.expected_heldout_status,
            status_path=args.status_path,
        )
    else:
        assert_untouched(args.split, status_path=args.status_path)

    finalists = load_finalists(args.finalists)
    registry_path = Path(args.registry_path)
    registry = ModelRegistry.from_yaml(registry_path, system=args.system)
    for name, assignments in finalists.items():
        validate_config(
            PrecisionConfig(f"final_{name}", dict(assignments)),
            registry=registry,
        )

    results_path = out_dir / "final_results.json"
    results: dict = (
        json.loads(results_path.read_text()) if results_path.exists() else {}
    )
    results.setdefault("configs", {})
    results.update(
        {
            "split": args.split,
            "seeds": list(seeds),
            "datasets": list(datasets),
            "n_tasks": None,
            "mock": args.mock,
            "system": args.system,
            "registry_path": str(registry_path),
            "prior_heldout_status": heldout_status(
                args.split, status_path=args.status_path
            ),
            "second_touch_declaration": args.second_touch_declaration,
        }
    )

    audit: list[dict] = []
    for name, assignments in finalists.items():
        done = results["configs"].get(name)
        if done and done.get("status") == "ok":
            print(f"[skip] {name}: already evaluated (resume)")
            continue
        cfg = PrecisionConfig(f"final_{name}", dict(assignments))
        per_dataset: dict[str, list[float]] = {}
        run_ids: list[str] = []
        for dataset in datasets:
            record = evaluate(
                cfg,
                split=args.split,
                mode="e2e",
                n_tasks=None,
                seeds=list(seeds),
                system=args.system,
                registry_path=registry_path,
                mock=args.mock,
                dataset=dataset,
                n_gpus=args.n_gpus or (len(gpu_pool) if gpu_pool else 2),
                n_workers=args.n_workers,
                gpu_pool=gpu_pool,
                runs_root=runs_root,
            )
            run_ids.append(record.run_id)
            per_dataset[dataset] = [float(s) for s in record.metrics["per_seed"]]
        suite = suite_from_per_dataset(per_dataset, seeds)
        results["configs"][name] = {
            "status": "ok",
            "assignments": dict(assignments),
            "per_dataset": per_dataset,
            "suite_per_seed": list(suite),
            "suite_mean": statistics.mean(suite),
            "suite_std": statistics.stdev(suite) if len(suite) > 1 else 0.0,
            "run_ids": run_ids,
        }
        results_path.write_text(json.dumps(results, indent=2))
        audit.extend(_audit_sample(name, run_ids, runs_root))
        print(
            f"[done] {name}: suite {statistics.mean(suite):.4f} "
            f"± {results['configs'][name]['suite_std']:.4f}"
        )

    (out_dir / "scorer_audit.json").write_text(
        json.dumps(
            {
                "note": "manual spot-check these traces before reporting",
                "samples": audit,
            },
            indent=2,
        )
    )

    stamp = flip_status(args.split, out_dir.name, status_path=args.status_path)
    results["heldout_touch"] = stamp
    results_path.write_text(json.dumps(results, indent=2))
    print(f"[heldout] {args.split} -> {stamp}")


if __name__ == "__main__":
    main()
