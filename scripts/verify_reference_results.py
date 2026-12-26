#!/usr/bin/env python
"""Recompute and cross-check the CAMP and CAMP+Birkhoff reference results."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from masq.models import PrecisionConfig, measured_vram_gb  # noqa: E402
from masq.models.registry import ModelRegistry  # noqa: E402
from masq.search.gate import load_physical_vram_table  # noqa: E402

SLOTS = [f"agent_{i:02d}" for i in range(1, 11)]
RAW_TOL = 1e-12
MEM_TOL = 1e-3 + 1e-9
SOURCE_COMMIT = "f46d9696d9ee2988b5c5a30f961f8f382e07b1ea"
UPSTREAM_COMMIT = "f397b386e11f448dfbb5fd16c152856c1f35a61f"

ROW_LABELS = {
    "Uniform all-fp": "uniform:all_fp",
    "Uniform all-int8": "uniform:all_int8",
    "Uniform all-int4": "uniform:all_int4",
    "CAMP 58 GiB (four-tier)": "camp_58_four_tier",
    "CAMP + Birkhoff 58 GiB (five-tier)": "camp_birkhoff_five_tier",
}
MENU_LABELS = {
    "four_tier": "four-tier",
    "five_tier_birkhoff": "five-tier+birkhoff",
}
RAW_NAMES = (
    "first_touch_heldout.json",
    "exp164_heldout.json",
    "exp164_dev_validation.json",
    "exp169_heldout.json",
    "exp169_dev_validation.json",
)


class Reporter:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def report(self, ok: bool, label: str, detail: str = "") -> None:
        if ok:
            self.passed += 1
            print(f"PASS {label}")
        else:
            self.failed += 1
            suffix = f" — {detail}" if detail else ""
            print(f"FAIL {label}{suffix}")

    def close(self, label: str, actual: float, expected: float, tol: float) -> None:
        ok = abs(float(actual) - float(expected)) <= tol
        detail = f"actual={actual!r}, expected={expected!r}, tol={tol}"
        self.report(ok, label, detail if not ok else "")


def _walk_strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        out: list[str] = []
        for key, value in obj.items():
            out.extend(_walk_strings(key))
            out.extend(_walk_strings(value))
        return out
    if isinstance(obj, list):
        out = []
        for value in obj:
            out.extend(_walk_strings(value))
        return out
    return []


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _config_hash(assignments: dict[str, str]) -> str:
    return PrecisionConfig("verify", dict(assignments)).config_hash()


def _recompute_mean_std(values: list[float]) -> tuple[float, float]:
    vals = [float(value) for value in values]
    return statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0


def _assignment_list(assignments: dict[str, str]) -> list[str]:
    return [assignments[slot] for slot in SLOTS]


def _strings_ok(obj: Any) -> bool:
    return not any(
        "/home/" in value or "/Users/" in value or "MAS_10" in value
        for value in _walk_strings(obj)
    )


def _check_final_block(rep: Reporter, name: str, data: dict) -> None:
    rep.report(
        data["split"] == "test_v2"
        and list(data["seeds"]) == [201, 202, 203, 204, 205]
        and list(data["datasets"]) == ["gsm8k", "arithchain"]
        and data["mock"] is False,
        f"{name}: heldout protocol metadata",
    )
    for cfg_name, entry in sorted(data["configs"].items()):
        tag = f"{name}.{cfg_name}"
        per_dataset = entry["per_dataset"]
        suite_calc = [
            statistics.mean(
                float(per_dataset[dataset][i]) for dataset in data["datasets"]
            )
            for i in range(len(data["seeds"]))
        ]
        rep.report(
            len(entry["suite_per_seed"]) == len(suite_calc)
            and all(
                abs(actual - float(expected)) <= RAW_TOL
                for actual, expected in zip(suite_calc, entry["suite_per_seed"])
            ),
            f"{tag}: per-seed suite mean recomputed from per_dataset",
        )
        mean, std = _recompute_mean_std(entry["suite_per_seed"])
        rep.close(f"{tag}: suite_mean exact", mean, entry["suite_mean"], RAW_TOL)
        rep.close(f"{tag}: suite_std exact", std, entry["suite_std"], RAW_TOL)
        config_hash = _config_hash(entry["assignments"])
        rep.report(
            config_hash == entry["config_hash"]
            and entry["run_ids"][0].split("_")[1] == config_hash
            and sorted(entry["assignments"]) == SLOTS,
            f"{tag}: config_hash matches assignments and run_ids",
        )


def _check_validation_block(rep: Reporter, name: str, data: dict) -> None:
    meta = data["meta"]
    rep.report(
        list(data["new_seeds"]) == [101, 102, 103, 104, 105]
        and not set(data["new_seeds"]) & set(meta["eval_seeds_used"])
        and meta["seeds_disjoint"] is True,
        f"{name}: validation seeds disjoint from eval seeds",
    )
    finalist_hashes = []
    for finalist in data["finalists"]:
        config_hash = _config_hash(finalist["assignments"])
        finalist_hashes.append(finalist["config_hash"])
        mean, std = _recompute_mean_std(finalist["reeval_scores"])
        rep.close(
            f"{name}:{finalist['config_hash']}: finalist mean",
            mean,
            finalist["reeval_mean"],
            RAW_TOL,
        )
        rep.close(
            f"{name}:{finalist['config_hash']}: finalist std",
            std,
            finalist["reeval_std"],
            RAW_TOL,
        )
        rep.report(
            config_hash == finalist["config_hash"],
            f"{name}:{finalist['config_hash']}: assignment hash",
        )
    top_finalist = data["finalists"][0]
    rep.report(
        data["champion"]["config_hash"] in finalist_hashes
        and data["champion"]["config_hash"] == top_finalist["config_hash"]
        and abs(float(data["champion_score"]) - float(top_finalist["reeval_mean"]))
        <= RAW_TOL,
        f"{name}: champion hash/score link to top finalist",
    )
    ledger = meta.get("budget_ledger")
    if ledger is not None:
        rep.report(
            sum(
                int(value)
                for key, value in ledger.items()
                if key not in ("budget_evals", "total")
            )
            == int(ledger["total"])
            and int(ledger["total"]) <= int(ledger["budget_evals"]),
            f"{name}: validation ledger internally consistent",
        )


def _md_rows(text: str, heading: str) -> list[list[str]]:
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == heading)
    except StopIteration:
        return []
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if all(set(cell) <= {"-", ":", " "} for cell in cells):
                continue
            rows.append(cells)
    return rows


def _parse_score_cell(cell: str) -> tuple[float | None, float | None]:
    if cell.strip() in ("—", "-", ""):
        return None, None
    match = re.fullmatch(r"([0-9.]+)(?:\s*±\s*([0-9.]+))?", cell.strip())
    if not match:
        raise ValueError(f"unrecognized score cell {cell!r}")
    return float(match.group(1)), float(match.group(2)) if match.group(2) else None


def _fmt_seeds(entry: dict) -> str:
    seeds = entry.get("search_seeds")
    if seeds is None:
        return "n/a"
    if len(seeds) == 1:
        return f"[{seeds[0]}] (pilot)"
    return "[" + ", ".join(str(seed) for seed in seeds) + "]"


def _load_registries_and_mem(root: Path) -> dict:
    reg4 = ModelRegistry.from_yaml(
        root / "configs/precision/registry.yaml", system="target10"
    )
    reg5 = ModelRegistry.from_yaml(
        root / "configs/precision/registry_birkhoff.yaml", system="target10"
    )
    return {
        "four_tier": (
            reg4,
            load_physical_vram_table(root / "configs/precision/physical_vram.yaml"),
        ),
        "five_tier_birkhoff": (
            reg5,
            load_physical_vram_table(
                root / "configs/precision/physical_vram_birkhoff.yaml"
            ),
        ),
    }


def _check_ref_against_raw(
    rep: Reporter,
    key: str,
    entry: dict,
    raw: dict[str, Any],
    registries: dict,
    root: Path,
) -> None:
    assignments = dict(zip(SLOTS, entry["assignments"]))
    tag = f"reference:{key}"

    def link_heldout(source_name: str, raw_name: str) -> None:
        raw_entry = raw[f"{source_name}.json"]["configs"][raw_name]
        rep.report(
            entry["assignments"] == _assignment_list(raw_entry["assignments"])
            and entry.get("config_hash") == raw_entry["config_hash"],
            f"{tag}: assignments/config_hash match {raw_name}",
        )
        rep.report(
            entry["heldout_mean"] == round(raw_entry["suite_mean"], 3)
            and entry["heldout_std"] == round(raw_entry["suite_std"], 3),
            f"{tag}: heldout mean/std match {raw_name}",
        )

    def link_validation(source_name: str) -> None:
        validation = raw[f"{source_name}.json"]
        finalist = validation["finalists"][0]
        rep.report(
            entry["assignments"] == _assignment_list(finalist["assignments"])
            and entry.get("config_hash") == finalist["config_hash"],
            f"{tag}: assignments/config_hash match {source_name} champion",
        )
        rep.report(
            entry["development_mean"] == round(finalist["reeval_mean"], 3)
            and entry["development_std"] == round(finalist["reeval_std"], 3),
            f"{tag}: development mean/std match {source_name}",
        )
        rep.report(
            entry["search_seeds"] == validation["arm_provenance"]["search_seeds"]
            and entry["champion_search_seed"] == validation["search_seed"],
            f"{tag}: search seed provenance matches {source_name}",
        )

    if key.startswith("uniform:"):
        link_heldout("first_touch_heldout", key.split(":", 1)[1])
    elif key == "camp_58_four_tier":
        link_heldout("exp164_heldout", "exp164_champion")
        link_validation("exp164_dev_validation")
        cfg = yaml.safe_load((root / "configs/experiments/camp_58.yaml").read_text())
        frozen = _load_json(root / "configs/heldout_finalists.json")["configs"][
            "camp_rank_mlp"
        ]
        rep.report(
            raw["exp164_dev_validation.json"]["arm_provenance"]["kernel"]
            == cfg["kernel"]
            == "rank_mlp"
            and cfg["search_seeds"] == [0]
            and cfg["budget_evals"] == 50
            and assignments == frozen,
            f"{tag}: config and frozen finalist match EXP-164",
        )
    elif key == "camp_birkhoff_five_tier":
        link_heldout("exp169_heldout", "exp169_champion")
        link_validation("exp169_dev_validation")
        validation = raw["exp169_dev_validation.json"]
        finalist = validation["finalists"][0]
        heldout = raw["exp169_heldout.json"]["configs"]["exp169_champion"]
        provenance = validation["arm_provenance"]
        cfg = yaml.safe_load(
            (root / "configs/experiments/camp_birkhoff.yaml").read_text()
        )
        rep.report(
            cfg["kernel"] == provenance["kernel"] == "rank_mlp"
            and cfg["search_seeds"] == [0, 1, 2]
            and provenance["search_seeds"] == [0, 1, 2]
            and entry["search_seeds"] == [0, 1, 2]
            and entry["champion_search_seed"] == 2
            and validation["search_seed"] == 2
            and cfg["budget_evals"] == 150
            and provenance["budget_evals"] == 150
            and provenance["space_full"] == 5**10,
            f"{tag}: search seed/budget/menu match config & raw",
        )
        rep.report(
            validation["champion"]["config_hash"] == finalist["config_hash"]
            == heldout["config_hash"] == entry["config_hash"]
            == "93c110e4c9672722"
            and validation["champion"]["assignments"] == heldout["assignments"]
            == assignments
            and abs(float(finalist["reeval_mean"]) - 0.704) <= RAW_TOL
            and abs(float(finalist["reeval_std"]) - 0.027018512172212617) <= RAW_TOL,
            f"{tag}: dev/heldout champion identity and development score",
        )
        frozen = _load_json(root / "configs/heldout_birkhoff_finalists.json")[
            "configs"
        ]["camp_birkhoff"]
        rep.report(
            assignments == frozen,
            f"{tag}: assignments match heldout_birkhoff_finalists.json",
        )
    else:
        rep.report(False, f"{tag}: unknown reference key")

    registry, physical = registries[entry["menu"]]
    exact_memory = measured_vram_gb(
        PrecisionConfig("verify", assignments), registry, physical
    )
    rep.close(
        f"{tag}: memory_gib vs physical table",
        entry["memory_gib"],
        exact_memory,
        MEM_TOL,
    )
    rep.report(
        all(tier in registry.tiers_of(slot) for slot, tier in assignments.items()),
        f"{tag}: all tiers legal in bundle registry",
    )


def _check_readme(rep: Reporter, root: Path, ref: dict, only: set[str] | None) -> None:
    readme = (root / "README.md").read_text()
    rows = _md_rows(readme, "## Reference results")
    row_map = {row[0]: row for row in rows if len(row) == 6 and row[0] in ROW_LABELS}
    wanted = {
        label
        for label, key in ROW_LABELS.items()
        if only is None or key in only
    }
    rep.report(
        set(row_map) == set(ROW_LABELS) if only is None else wanted <= set(row_map),
        "README Reference results table has expected rows",
        f"found={sorted(row_map)}",
    )
    for label, key in ROW_LABELS.items():
        if only is not None and key not in only:
            continue
        if label not in row_map:
            continue
        row = row_map[label]
        entry = ref["uniform_baselines_heldout"][key.split(":")[1]] if key.startswith(
            "uniform:"
        ) else ref[key]
        try:
            dev_mean, dev_std = _parse_score_cell(row[4])
            heldout_mean, heldout_std = _parse_score_cell(row[5])
            row_ok = (
                row[1] == MENU_LABELS[entry["menu"]]
                and row[2] == _fmt_seeds(entry)
                and abs(float(row[3]) - entry["memory_gib"]) <= 1e-9
                and dev_mean == entry.get("development_mean")
                and dev_std == entry.get("development_std")
                and heldout_mean == entry.get("heldout_mean")
                and heldout_std == entry.get("heldout_std")
            )
        except ValueError as exc:
            rep.report(False, f"README row {label} parse", str(exc))
            continue
        rep.report(row_ok, f"README row matches reference_results: {label}", str(row))


def _check_release_metadata(rep: Reporter, root: Path) -> None:
    manifest = _load_json(root / "RELEASE_MANIFEST.json")
    rep.report(
        manifest["source_commit"] == SOURCE_COMMIT
        and manifest["birkhoff_upstream"]["commit"] == UPSTREAM_COMMIT
        and manifest["paper_gpu_results_rerun_performed_in_bundle"] is False
        and manifest["birkhoff_tiny_gpu_smoke_performed"] is True
        and manifest["heldout_evaluated_or_touched_by_bundle"] is False
        and manifest["project_license"] == "Apache-2.0"
        and manifest["license_file"] == "LICENSE"
        and _strings_ok(manifest),
        "RELEASE_MANIFEST.json provenance and Apache-2.0 metadata",
    )
    license_text = (root / "LICENSE").read_text()
    upstream_license = (
        root / "licenses/Birkhoff-Model-Compression.LICENSE.upstream"
    ).read_text()
    notices = (root / "THIRD_PARTY_NOTICES.md").read_text()
    rep.report(
        license_text.startswith("                                 Apache License")
        and "Version 2.0, January 2004" in license_text
        and upstream_license.startswith(
            "                                 Apache License"
        )
        and all(
            word in notices
            for word in ("GPTQ", "AWQ", "Birkhoff", "Qwen", "CC BY 4.0")
        ),
        "Apache-2.0 LICENSE and third-party notices",
    )
    pyproject = (root / "pyproject.toml").read_text()
    rep.report(
        "optuna" not in pyproject
        and '"llmcompressor==0.14.0.1"' in pyproject
        and 'license = "Apache-2.0"' in pyproject
        and 'license-files = ["LICENSE"]' in pyproject,
        "pyproject focused dependencies and Apache-2.0 license file",
    )


def verify_all(root: Path = ROOT, only: set[str] | None = None) -> tuple[int, int]:
    """Run offline checks under `root` and return (passed, failed) counts."""
    rep = Reporter()
    raw: dict[str, Any] = {}
    for filename in RAW_NAMES:
        try:
            raw[filename] = _load_json(root / "reference" / "raw" / filename)
        except Exception as exc:
            rep.report(False, f"load raw {filename}", str(exc))
    if len(raw) != len(RAW_NAMES):
        return rep.passed, rep.failed

    rep.report(
        all(_strings_ok(value) for value in raw.values()),
        "raw JSON files contain no personal absolute paths",
    )
    for filename in (
        "first_touch_heldout.json",
        "exp164_heldout.json",
        "exp169_heldout.json",
    ):
        _check_final_block(rep, filename, raw[filename])
    for filename in ("exp164_dev_validation.json", "exp169_dev_validation.json"):
        _check_validation_block(rep, filename, raw[filename])

    ref = _load_json(root / "reference_results.json")
    rep.report(
        set(ref) == {
            "protocol",
            "uniform_baselines_heldout",
            "camp_58_four_tier",
            "camp_birkhoff_five_tier",
        }
        and set(ref["uniform_baselines_heldout"]) == {"all_fp", "all_int8", "all_int4"},
        "reference_results.json contains exactly the released rows",
    )
    registries = _load_registries_and_mem(root)
    for key in ROW_LABELS.values():
        if only is not None and key not in only:
            continue
        entry = ref["uniform_baselines_heldout"][key.split(":")[1]] if key.startswith(
            "uniform:"
        ) else ref[key]
        try:
            _check_ref_against_raw(rep, key, entry, raw, registries, root)
        except Exception as exc:
            rep.report(False, f"reference:{key}: cross-check exception", str(exc))

    for prefix in ("164", "169"):
        rep.report(
            raw[f"exp{prefix}_heldout.json"]["configs"][f"exp{prefix}_champion"][
                "assignments"
            ]
            == raw[f"exp{prefix}_dev_validation.json"]["champion"]["assignments"],
            f"EXP-{prefix} development and heldout assignments identical",
        )

    _check_readme(rep, root, ref, only)
    _check_release_metadata(rep, root)
    return rep.passed, rep.failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="release root")
    parser.add_argument(
        "--only",
        default=None,
        help="comma-separated reference keys to check in README/reference tables",
    )
    args = parser.parse_args()
    only = set(args.only.split(",")) if args.only else None
    passed, failed = verify_all(args.root.resolve(), only)
    print(f"\nSummary: {passed} passed, {failed} failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
