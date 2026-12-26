#!/usr/bin/env python
"""Run one experiment arm end to end (M0 main loop, ARCHITECTURE.md §3.7).

Thin argparse shell over the public facade `masq.api.run_arm`: loads one
experiment cell YAML (one matrix cell = one arm) and prints the champion
plus the budget ledger. The run record v2 lands under
`<runs-root>/<run_id>/`.

Usage:
    python scripts/run_arm.py --config configs/experiments/mock.yaml --mock
    python scripts/run_arm.py --config <cell.yaml> --gpus 1,2 [--n-gpus 2]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from masq.api import run_arm  # noqa: E402
from masq.eval.harness import DEFAULT_RUNS_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="experiment cell YAML")
    parser.add_argument("--mock", action="store_true", help="zero-GPU mock mode")
    parser.add_argument("--gpus", default=None, help="comma-separated GPU pool")
    parser.add_argument("--n-gpus", type=int, default=None,
                        help="resident-cluster size (default: pool size or 2)")
    parser.add_argument("--n-workers", type=int, default=1,
                        help="task-level concurrency (real mode only)")
    parser.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    args = parser.parse_args()

    if not args.mock and args.gpus is None:
        parser.error("pass --mock (zero-GPU) or --gpus 1,2 (real mode)")
    gpu_pool = (
        [int(x) for x in args.gpus.split(",")] if args.gpus is not None else None
    )

    result = run_arm(
        args.config,
        mock=args.mock,
        gpu_pool=gpu_pool,
        n_gpus=args.n_gpus,
        n_workers=args.n_workers,
        runs_root=args.runs_root,
    )

    print(f"[done] run_dir={result.run_dir}")
    if result.champion is None:
        print("[champion] none — arm screened out (no complete trials)")
    else:
        print(f"[champion] {result.champion.name} "
              f"reeval_mean={result.champion_score:.4f}")
        print(f"[champion assignments] {dict(result.champion.assignments)}")
    print(f"[ledger] {json.dumps(result.ledger.to_dict())}")


if __name__ == "__main__":
    main()
