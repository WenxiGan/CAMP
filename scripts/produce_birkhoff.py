#!/usr/bin/env python
"""Produce a native Birkhoff HF checkpoint with per-tensor resume."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from masq.models.serving import pick_idle_gpus  # noqa: E402
from masq.produce.birkhoff import BirkhoffSettings, produce_birkhoff  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default=None, help="for example cuda:0 or cpu")
    parser.add_argument("--rect-l", type=float, default=0.1)
    parser.add_argument("--num-inner", default="1225,1600")
    parser.add_argument("--class-max", type=int, default=3)
    parser.add_argument("--loss-max", type=float, default=0.001)
    parser.add_argument("--loss-hope", type=float, default=0.001)
    parser.add_argument("--stop-mae", type=float, default=0.006)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    device = args.device
    if device is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = (
            os.environ.get("CUDA_VISIBLE_DEVICES")
            or str(pick_idle_gpus(1, min_free_mib=0)[0].index)
        )
        device = "cuda:0"
    settings = BirkhoffSettings(
        rect_l=args.rect_l,
        num_inner=tuple(int(value) for value in args.num_inner.split(",")),
        class_max=args.class_max,
        loss_max=args.loss_max,
        loss_hope=args.loss_hope,
        stop_mae=args.stop_mae,
    )
    print(f"[setup] device={device}, out={args.out}", flush=True)
    produce_birkhoff(
        args.base,
        args.out,
        settings=settings,
        device=device,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
