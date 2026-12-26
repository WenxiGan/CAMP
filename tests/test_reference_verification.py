from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/verify_reference_results.py"


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("MASQ_CACHE_TRANSFUSE", None)
    return env


def test_verify_reference_results_cli_from_outside_cwd(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 failed" in proc.stdout
    assert "PASS reference:camp_58_four_tier" in proc.stdout
    assert "PASS reference:camp_birkhoff_five_tier" in proc.stdout

    only = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--only",
            "camp_58_four_tier,camp_birkhoff_five_tier",
        ],
        cwd=tmp_path,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert only.returncode == 0, only.stdout + only.stderr


def _make_fixture_copy(dest: Path) -> Path:
    root = dest / "fixture_bundle"
    root.mkdir()
    for name in (
        "LICENSE",
        "reference_results.json",
        "README.md",
        "RELEASE_MANIFEST.json",
        "THIRD_PARTY_NOTICES.md",
        "pyproject.toml",
    ):
        shutil.copy2(ROOT / name, root / name)
    for name in ("reference", "configs", "licenses"):
        shutil.copytree(ROOT / name, root / name)
    return root


def _run_on_fixture(root: Path, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root)],
        cwd=cwd,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_verifier_fails_on_tampered_raw_scores(tmp_path: Path) -> None:
    root = _make_fixture_copy(tmp_path)
    raw_path = root / "reference/raw/exp164_heldout.json"
    raw = json.loads(raw_path.read_text())
    raw["configs"]["exp164_champion"]["per_dataset"]["gsm8k"][0] += 0.1
    raw_path.write_text(json.dumps(raw, indent=2))

    proc = _run_on_fixture(root, tmp_path)
    assert proc.returncode != 0
    assert (
        "FAIL exp164_heldout.json.exp164_champion: "
        "per-seed suite mean recomputed" in proc.stdout
    )
    assert "0 failed" not in proc.stdout


def test_verifier_fails_on_tampered_reference_and_readme(tmp_path: Path) -> None:
    root = _make_fixture_copy(tmp_path)
    ref_path = root / "reference_results.json"
    original_ref = ref_path.read_text()
    ref = json.loads(original_ref)
    ref["camp_58_four_tier"]["heldout_mean"] = 0.635
    ref_path.write_text(json.dumps(ref, indent=2))

    proc_ref = _run_on_fixture(root, tmp_path)
    assert proc_ref.returncode != 0
    assert "FAIL reference:camp_58_four_tier" in proc_ref.stdout

    ref_path.write_text(original_ref)
    readme_path = root / "README.md"
    readme = readme_path.read_text()
    assert "| 0.634 ± 0.004 |" in readme
    readme_path.write_text(
        readme.replace("| 0.634 ± 0.004 |", "| 0.635 ± 0.004 |", 1)
    )
    proc_md = _run_on_fixture(root, tmp_path)
    assert proc_md.returncode != 0
    assert (
        "FAIL README row matches reference_results: CAMP 58 GiB (four-tier)"
        in proc_md.stdout
    )


def test_verifier_fails_on_wrong_birkhoff_seed_provenance(tmp_path: Path) -> None:
    root = _make_fixture_copy(tmp_path)
    clean = _run_on_fixture(root, tmp_path)
    assert clean.returncode == 0, clean.stdout + clean.stderr

    ref_path = root / "reference_results.json"
    original_ref = ref_path.read_text()
    ref = json.loads(original_ref)
    ref["camp_birkhoff_five_tier"]["champion_search_seed"] = 0
    ref["camp_birkhoff_five_tier"]["search_seeds"] = [0]
    ref_path.write_text(json.dumps(ref, indent=2))
    proc_ref = _run_on_fixture(root, tmp_path)
    assert proc_ref.returncode != 0
    assert (
        "FAIL reference:camp_birkhoff_five_tier: "
        "search seed/budget/menu match config & raw" in proc_ref.stdout
    )

    ref_path.write_text(original_ref)
    cfg_path = root / "configs/experiments/camp_birkhoff.yaml"
    original_cfg = cfg_path.read_text()
    assert "search_seeds: [0, 1, 2]" in original_cfg
    cfg_path.write_text(
        original_cfg.replace("search_seeds: [0, 1, 2]", "search_seeds: [0]", 1)
    )
    proc_cfg = _run_on_fixture(root, tmp_path)
    assert proc_cfg.returncode != 0
    assert (
        "FAIL reference:camp_birkhoff_five_tier: "
        "search seed/budget/menu match config & raw" in proc_cfg.stdout
    )


def test_verifier_fails_on_tampered_manifest_commit(tmp_path: Path) -> None:
    root = _make_fixture_copy(tmp_path)
    manifest_path = root / "RELEASE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source_commit"] = "0" * 40
    manifest_path.write_text(json.dumps(manifest, indent=2))
    proc = _run_on_fixture(root, tmp_path)
    assert proc.returncode != 0
    assert "FAIL RELEASE_MANIFEST.json provenance" in proc.stdout


def test_release_pins_notices_and_clean_paths() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert "optuna" not in pyproject
    for pin in (
        '"llmcompressor==0.14.0.1"',
        '"compressed-tensors==0.19.0"',
        '"datasets==5.2.0"',
        '"transformers==5.17.0"',
        '"accelerate==1.15.0"',
    ):
        assert pin in pyproject

    lic = (ROOT / "licenses/Birkhoff-Model-Compression.LICENSE.upstream").read_bytes()
    assert hashlib.sha256(lic).hexdigest() == (
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
    )
    assert (ROOT / "LICENSE").read_text().startswith(
        "                                 Apache License"
    )

    manifest = json.loads((ROOT / "RELEASE_MANIFEST.json").read_text())
    assert manifest["source_commit"] == (
        "f46d9696d9ee2988b5c5a30f961f8f382e07b1ea"
    )
    assert manifest["project_license"] == "Apache-2.0"
    assert manifest["paper_gpu_results_rerun_performed_in_bundle"] is False
    assert manifest["birkhoff_tiny_gpu_smoke_performed"] is True

    texts = [
        (ROOT / name).read_text()
        for name in (
            "README.md",
            "THIRD_PARTY_NOTICES.md",
            "RELEASE_MANIFEST.json",
            "reference_results.json",
            "pyproject.toml",
        )
    ]
    texts.extend(path.read_text() for path in (ROOT / "reference/raw").glob("*.json"))
    for text in texts:
        assert "/home/" not in text
        assert "MAS_10" not in text
