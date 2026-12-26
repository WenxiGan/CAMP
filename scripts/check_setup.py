#!/usr/bin/env python
"""Check model paths and physical-memory accounting without loading weights."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from masq.models import PrecisionConfig, measured_vram_gb  # noqa: E402
from masq.models.registry import ModelRegistry  # noqa: E402
from masq.search.gate import load_physical_vram_table  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="configs/precision/registry.yaml")
    parser.add_argument(
        "--physical-table", default="configs/precision/physical_vram.yaml"
    )
    args = parser.parse_args()

    registry_path = ROOT / args.registry
    registry = ModelRegistry.from_yaml(registry_path, system="target10")
    physical = load_physical_vram_table(ROOT / args.physical_table)
    paths = {
        str(source.path)
        for slot in sorted(registry.slots)
        for source in (registry.spec(slot).tier_source or {}).values()
    }

    missing = []
    for path in sorted(paths):
        config_path = Path(path) / "config.json"
        measured = path in physical
        exists = config_path.is_file()
        print(
            f"[{'ok' if exists and measured else 'missing'}] "
            f"weights={exists} memory_entry={measured} {path}"
        )
        if not exists or not measured:
            missing.append(path)

    uniform = {
        name: {slot: tier for slot in sorted(registry.slots)}
        for name, tier in (("all_fp", "fp"), ("all_int8", "int8"), ("all_int4", "int4"))
    }
    for name, assignments in uniform.items():
        memory = measured_vram_gb(
            PrecisionConfig(name, assignments), registry, physical
        )
        print(f"[memory] {name}: {memory:.6f} GiB (shared static lookup)")

    if missing:
        raise SystemExit(
            f"\n{len(missing)} model paths are incomplete. Prepare the exact "
            "directories above; no tier substitution is performed."
        )
    print("\nSetup check passed; no model weights were loaded.")


if __name__ == "__main__":
    main()
