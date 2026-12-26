from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from masq import _birkhoff_vendor
from masq.eval.harness import evaluate
from masq.models import ConfigError, ModelRegistry, PrecisionConfig
from masq.models.registry import TierSource
from masq.models.serving import _quantization_args

ROOT = Path(__file__).resolve().parents[1]


def test_birkhoff_plugin_paths_and_pinned_commit() -> None:
    assert _birkhoff_vendor.UPSTREAM_COMMIT == (
        "f397b386e11f448dfbb5fd16c152856c1f35a61f"
    )
    readme = (ROOT / "README.md").read_text()
    assert _birkhoff_vendor.UPSTREAM_COMMIT in readme
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert 'birkhoff = "masq.models.vllm_birkhoff:register"' in pyproject
    assert "optuna" not in pyproject

    assert _quantization_args("birkhoff-vllm") == ["--quantization", "birkhoff"]
    assert _quantization_args("humming") == ["--quantization", "humming"]
    assert _quantization_args("gptq") == []

    registry = ModelRegistry.from_yaml(
        ROOT / "configs/precision/registry_birkhoff.yaml", system="target10"
    )
    for slot in registry.slots:
        source = (registry.spec(slot).tier_source or {})["birkhoff"]
        assert source.kernel == "birkhoff-vllm"
        assert source.path.name.endswith("-Birkhoff-vLLM-bf16")

    upstream_root = ROOT / "external/Birkhoff-Model-Compression"
    if (upstream_root / ".git").exists():
        _birkhoff_vendor.verify_upstream_commit(upstream_root)
        actual = subprocess.run(
            ["git", "-C", str(upstream_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert actual == _birkhoff_vendor.UPSTREAM_COMMIT


def test_verify_upstream_commit_rejects_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, stdout="0" * 40 + "\n")

    monkeypatch.setattr(_birkhoff_vendor.subprocess, "run", fake_run)
    with pytest.raises(ConfigError, match="expected pinned commit"):
        _birkhoff_vendor.verify_upstream_commit(tmp_path)


def test_pinned_upstream_modules_load_without_matplotlib() -> None:
    pytest.importorskip("safetensors")
    pytest.importorskip("triton")
    upstream = ROOT / "external/Birkhoff-Model-Compression"
    if not (upstream / "utils/model_encode.py").is_file():
        pytest.skip("pinned upstream checkout is not present")
    modules = _birkhoff_vendor.upstream_modules()
    assert len(modules) == 4
    assert modules[0].__name__.startswith("masq._birkhoff_upstream.")


class _FakeCluster:
    placement = {"agent_01": 0}
    physical_vram_gb = 1.0
    sharing_groups: list[dict] = []
    gpu_pool = [0]

    def model_for(self, slot: str, precision: str):
        raise AssertionError("e2e scoring is stubbed in dispatch test")


def test_harness_dispatches_vllm_and_native_hf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import masq.eval.harness as harness
    import masq.models.serving_local as serving_local

    base = ModelRegistry.from_yaml(
        ROOT / "configs/precision/registry_birkhoff.yaml", system="target10"
    )
    native_specs = {}
    for slot in sorted(base.slots):
        spec = base.spec(slot)
        sources = dict(spec.tier_source or {})
        birk = sources["birkhoff"]
        native_path = Path(str(birk.path).replace("-vLLM-bf16", ""))
        sources["birkhoff"] = TierSource(native_path, "birkhoff")
        native_specs[slot] = replace(spec, tier_source=sources)
    native_registry = ModelRegistry("target10", native_specs)

    assignments = {slot: "int4" for slot in sorted(base.slots)}
    assignments["agent_10"] = "birkhoff"
    cfg = PrecisionConfig("mixed", assignments)

    calls: list[str] = []

    def fake_vllm(registry, cfg, **kwargs):
        calls.append("vllm")
        registry.attach_cluster(_FakeCluster())
        return _FakeCluster()

    def fake_local(registry, cfg, **kwargs):
        calls.append("local")
        registry.attach_cluster(_FakeCluster())
        return _FakeCluster()

    monkeypatch.setattr(harness, "acquire_cluster", fake_vllm)
    monkeypatch.setattr(serving_local, "acquire_local_cluster", fake_local)
    monkeypatch.setattr(
        harness,
        "_score_e2e",
        lambda cfg, tasks, seeds, *args, **kwargs: ([1.0] * len(seeds), []),
    )

    reg_path = ROOT / "configs/precision/registry_birkhoff.yaml"
    vllm_rec = evaluate(
        cfg,
        split="search",
        mode="e2e",
        n_tasks=1,
        seeds=[1],
        system="target10",
        registry_path=reg_path,
        mock=False,
        dataset="synthetic",
        runs_root=tmp_path / "vllm",
    )
    assert calls == ["vllm"]
    assert vllm_rec.metrics["score_mean"] == 1.0
    assert vllm_rec.dataset_version

    monkeypatch.setattr(
        harness.ModelRegistry,
        "from_yaml",
        classmethod(lambda cls, path, system: native_registry),
    )
    calls.clear()
    rec_native = evaluate(
        cfg,
        split="search",
        mode="e2e",
        n_tasks=1,
        seeds=[1],
        system="target10",
        registry_path=reg_path,
        mock=False,
        dataset="synthetic",
        runs_root=tmp_path / "native",
    )
    assert calls == ["local"]
    assert rec_native.metrics["score_mean"] == 1.0


def test_all_scripts_help_and_no_host_paths() -> None:
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    forbidden = ("/home/wenxigan2", "quantize_missing")
    for folder in ("src", "scripts", "configs"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".json"}:
                text = path.read_text()
                for token in forbidden:
                    assert token not in text, f"{path} contains {token}"

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    for script in sorted((ROOT / "scripts").glob("*.py")):
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"{script.name}: {proc.stderr}"


def test_birkhoff_plugin_register_idempotent() -> None:
    pytest.importorskip("vllm")
    from vllm.model_executor.models.qwen2 import Qwen2Model

    from masq.models.vllm_birkhoff import register

    register()
    first = Qwen2Model.load_weights
    register()
    assert Qwen2Model.load_weights is first
