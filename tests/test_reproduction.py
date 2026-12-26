from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import masq
from masq.models import PrecisionConfig, measured_vram_gb
from masq.models.registry import ModelRegistry
from masq.search.gate import load_physical_vram_table
from masq.search.kernels.rank_surrogate import (
    RankSurrogateKernel,
    eq1_iii_preference_order,
    preference_labels,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/precision/registry.yaml"
PHYSICAL = ROOT / "configs/precision/physical_vram.yaml"


def test_preference_order_and_labels() -> None:
    records = [
        ((("slot", "fp"),), 0.8, -1.0),
        ((("slot", "int8"),), 0.8, -2.0),
        ((("slot", "int4"),), 0.7, -1.0),
        ((("slot", "int3"),), None, 1.0),
    ]
    ordered = eq1_iii_preference_order(records)
    assert [key[0][1] for key in ordered] == ["int8", "fp", "int4", "int3"]
    labels = preference_labels(ordered)
    assert [labels[key] for key in ordered] == pytest.approx([1.0, 2 / 3, 1 / 3, 0.0])


def test_rank_mlp_is_seed_reproducible() -> None:
    tiers = {f"agent_{i:02d}": ["fp", "int8", "int4"] for i in range(3)}

    def constraint(assignment: dict[str, str]) -> float:
        costs = {"fp": 4.0, "int8": 2.0, "int4": 1.0}
        return sum(costs[tier] for tier in assignment.values()) - 6.0

    def trajectory(seed: int) -> list[dict[str, str]]:
        from masq.models import PrecisionConfig
        from masq.search.kernels.base import Trial

        kernel = RankSurrogateKernel(tiers, seed, constraint)
        proposals = []
        for index in range(15):
            assignment = kernel.suggest([])
            kernel.tell(Trial(
                trial_id=index,
                assignment=assignment,
                cfg=PrecisionConfig(f"t{index}", assignment),
                score=float(index) / 20.0,
                status="complete",
                budget_charged=1,
            ))
            proposals.append(assignment)
        return proposals

    assert trajectory(7) == trajectory(7)
    assert trajectory(7) != trajectory(8)


def test_portable_memory_table_and_winner() -> None:
    registry = ModelRegistry.from_yaml(REGISTRY, system="target10")
    assert "/home/" not in PHYSICAL.read_text()
    physical = load_physical_vram_table(PHYSICAL)
    assert all(Path(path).is_relative_to(ROOT) for path in physical)

    finalists = json.loads((ROOT / "configs/heldout_finalists.json").read_text())
    winner = PrecisionConfig("winner", finalists["configs"]["camp_rank_mlp"])
    memory = measured_vram_gb(winner, registry, physical)
    assert memory == pytest.approx(56.994140625)

    uniform_int4 = PrecisionConfig(
        "all_int4", {slot: "int4" for slot in sorted(registry.slots)}
    )
    assert measured_vram_gb(uniform_int4, registry, physical) == pytest.approx(
        58.146484375
    )


def test_mock_end_to_end(tmp_path: Path) -> None:
    result = masq.run_arm(
        ROOT / "configs/experiments/mock.yaml",
        mock=True,
        runs_root=tmp_path / "runs",
    )
    assert result.champion is not None
    assert np.isfinite(result.champion_score)
    assert len(result.trajectories) == 1
    assert result.ledger.total == 20
    assert (result.run_dir / "checkpoint.json").is_file()
    assert (result.run_dir / "validation.json").is_file()


def test_birkhoff_registry_and_shared_memory() -> None:
    registry = ModelRegistry.from_yaml(
        ROOT / "configs/precision/registry_birkhoff.yaml", system="target10"
    )
    physical = load_physical_vram_table(
        ROOT / "configs/precision/physical_vram_birkhoff.yaml"
    )
    finalists = json.loads(
        (ROOT / "configs/heldout_birkhoff_finalists.json").read_text()
    )
    winner = PrecisionConfig("birkhoff", finalists["configs"]["camp_birkhoff"])
    assert all(registry.tiers_of(slot)[-1] == "birkhoff" for slot in registry.slots)
    assert measured_vram_gb(winner, registry, physical) == pytest.approx(
        55.20703125
    )


def test_kernel_factory_is_focused_on_rank_mlp() -> None:
    from masq.search.kernels import KERNEL_NAMES, build_kernel

    assert KERNEL_NAMES == ("rank_mlp",)
    with pytest.raises(ValueError, match="unknown kernel"):
        build_kernel("random", {}, 0)


def test_arithchain_benchmark_replay() -> None:
    benchmark = ROOT / "arithchain"
    proc = subprocess.run(
        [sys.executable, "generate.py", "--check"],
        cwd=benchmark,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK   search.jsonl (200 rows)" in proc.stdout
    assert "OK   test_v2.jsonl (100 rows)" in proc.stdout
    assert (benchmark / "LICENSE").is_file()
    assert (ROOT / "assets/CAMP_Workflow_V22.pdf").is_file()
