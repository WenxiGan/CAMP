"""Streaming Birkhoff production for Hugging Face causal language models."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from masq._birkhoff_vendor import (
    UPSTREAM_COMMIT,
    UPSTREAM_REPOSITORY,
    upstream_modules,
)
from masq.models.types import ConfigError

_FORMAT_VERSION = 1
_STATE_NAME = ".birkhoff-production.json"
_MANIFEST_NAME = "birkhoff_manifest.json"
_HF_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
)
_ENCODED_SUFFIXES = (
    "load_type",
    "encoded_index",
    "if_padding",
    "center_node",
    "farthest_node",
    "U",
    "K",
    "original_shape",
    "padding_bits",
    "uint_i",
    "origin_param",
)


@dataclass(frozen=True)
class BirkhoffSettings:
    """Upstream pair-trajectory search settings; defaults match its SAM demo."""

    rect_l: float = 0.1
    num_inner: tuple[int, ...] = (1225, 1600)
    class_max: int = 3
    loss_max: float = 0.001
    loss_hope: float = 0.001
    stop_mae: float = 0.006

    def __post_init__(self) -> None:
        if self.rect_l <= 0:
            raise ConfigError("rect_l must be positive")
        if not self.num_inner or any(u <= 0 or u > 65535 for u in self.num_inner):
            raise ConfigError("num_inner entries must be in [1, 65535]")
        if self.class_max < 0:
            raise ConfigError("class_max must be non-negative")
        if min(self.loss_max, self.loss_hope, self.stop_mae) < 0:
            raise ConfigError("loss thresholds must be non-negative")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _weight_map(base_path: Path) -> tuple[dict[str, Path], list[Path]]:
    index_path = base_path / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        names = {name: base_path / shard for name, shard in index["weight_map"].items()}
        files = sorted(set(names.values()))
    else:
        files = sorted(base_path.glob("*.safetensors"))
        names = {}
        for path in files:
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    if name in names:
                        raise ConfigError(f"duplicate source tensor {name!r}")
                    names[name] = path
    if not names or any(not path.is_file() for path in files):
        raise ConfigError(f"no complete safetensors checkpoint under {base_path}")
    return names, files


def _source_description(base_path: Path, files: list[Path]) -> dict:
    config_path = base_path / "config.json"
    return {
        "base_path": str(base_path.resolve()),
        "config_sha256": _sha256(config_path),
        "weight_files": [
            {"name": path.name, "bytes": path.stat().st_size} for path in files
        ],
    }


def _meta_model(base_path: Path):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(base_path)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
    model.tie_weights()
    return model


def _tensor_plan(model: nn.Module) -> tuple[list[str], set[str], set[str]]:
    state_names = list(model.state_dict())
    parameter_names = {name for name, _ in model.named_parameters()}
    linear_weights = {
        f"{name}.weight" if name else "weight"
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    }
    return state_names, parameter_names, linear_weights


def _add_tied_aliases(
    model: nn.Module,
    state_names: list[str],
    names: dict[str, Path],
) -> dict[str, str]:
    source_keys = {name: name for name in names}
    if not getattr(model.config, "tie_word_embeddings", False):
        return source_keys
    modules = dict(model.named_modules())
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    input_name = next(
        name for name, module in modules.items() if module is input_embeddings
    )
    output_name = next(
        name for name, module in modules.items() if module is output_embeddings
    )
    input_weight = f"{input_name}.weight"
    output_weight = f"{output_name}.weight"
    if output_weight in state_names and output_weight not in names:
        if input_weight not in names:
            raise ConfigError("tied output alias has no source input embedding")
        names[output_weight] = names[input_weight]
        source_keys[output_weight] = input_weight
    return source_keys


def _direct_encoding(name: str, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        f"{name}.load_type": torch.tensor([0], dtype=torch.uint8),
        f"{name}.origin_param": tensor,
    }


def _cpu_contiguous(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().to("cpu").contiguous().clone()
        for key, value in tensors.items()
    }


def _save_tensors_atomic(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    temporary = path.with_suffix(".tmp")
    save_file(_cpu_contiguous(tensors), str(temporary))
    os.replace(temporary, path)


def _dtype_name(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def _error_entry(original: torch.Tensor, rebuilt: torch.Tensor) -> dict[str, float]:
    if original.shape != rebuilt.shape:
        raise RuntimeError(
            f"rebuilt shape {tuple(rebuilt.shape)} != original {tuple(original.shape)}"
        )
    source = original.detach().float()
    restored = rebuilt.detach().float()
    if not torch.isfinite(restored).all():
        raise RuntimeError("Birkhoff reconstruction contains NaN or infinity")
    difference = restored - source
    absolute = difference.abs()
    return {
        "mae": absolute.mean().item(),
        "rmse": difference.square().mean().sqrt().item(),
        "max_abs_error": absolute.max().item(),
    }


def _settings_dict(settings: BirkhoffSettings) -> dict:
    value = asdict(settings)
    value["num_inner"] = list(settings.num_inner)
    return value


def _load_resume_state(
    out_dir: Path,
    source: dict,
    settings: BirkhoffSettings,
    resume: bool,
) -> dict:
    state_path = out_dir / _STATE_NAME
    final_path = out_dir / _MANIFEST_NAME
    expected_settings = _settings_dict(settings)
    if final_path.exists():
        manifest = json.loads(final_path.read_text())
        if not resume:
            raise ConfigError(f"completed output already exists: {out_dir}")
        if (
            manifest.get("source") != source
            or manifest.get("settings") != expected_settings
        ):
            raise ConfigError("existing artifact has a different source or settings")
        return manifest
    if state_path.exists():
        if not resume:
            raise ConfigError(f"partial output already exists: {out_dir}")
        state = json.loads(state_path.read_text())
        if state.get("source") != source or state.get("settings") != expected_settings:
            raise ConfigError("partial output has a different source or settings")
        return state
    existing = list(out_dir.iterdir())
    parts_dir = out_dir / ".parts"
    unexpected = [path for path in existing if path.name != ".parts"]
    if unexpected or (parts_dir.exists() and any(parts_dir.iterdir())):
        raise ConfigError(f"output directory is not empty: {out_dir}")
    return {
        "format_version": _FORMAT_VERSION,
        "complete": False,
        "source": source,
        "settings": expected_settings,
        "upstream": {
            "repository": UPSTREAM_REPOSITORY,
            "commit": UPSTREAM_COMMIT,
        },
        "created_at": _utc_now(),
        "started_monotonic": time.monotonic(),
        "tensors": [],
    }


def _finalize(
    out_dir: Path,
    state: dict,
    source_files: list[Path],
) -> dict:
    encoded: dict[str, torch.Tensor] = {}
    for entry in state["tensors"]:
        part_path = out_dir / entry["part"]
        part = load_file(str(part_path))
        overlap = set(encoded).intersection(part)
        if overlap:
            raise RuntimeError(f"duplicate encoded keys: {sorted(overlap)[:3]}")
        encoded.update(part)
    settings = state["settings"]
    encoded["rect_l"] = torch.tensor(settings["rect_l"], dtype=torch.float32)
    encoded["num_inner_list"] = torch.tensor(settings["num_inner"], dtype=torch.int64)
    final_path = out_dir / "hyper_model.safetensors"
    _save_tensors_atomic(final_path, encoded)
    del encoded

    compressed = [entry for entry in state["tensors"] if entry["load_type"] != 0]
    error_numel = sum(entry["numel"] for entry in compressed)
    absolute_sum = sum(entry["mae"] * entry["numel"] for entry in compressed)
    square_sum = sum(entry["rmse"] ** 2 * entry["numel"] for entry in compressed)
    source_bytes = sum(path.stat().st_size for path in source_files)
    encoded_bytes = final_path.stat().st_size
    state.update(
        complete=True,
        completed_at=_utc_now(),
        format="birkhoff-packed-safetensors-v1",
        hyper_model_sha256=_sha256(final_path),
        environment={
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        totals={
            "tensors": len(state["tensors"]),
            "numel": sum(entry["numel"] for entry in state["tensors"]),
            "compressed_numel": error_numel,
            "passthrough_numel": sum(
                entry["numel"] for entry in state["tensors"] if entry["load_type"] == 0
            ),
            "mae_fallback_tensors": sum(
                bool(entry.get("mae_fallback")) for entry in state["tensors"]
            ),
            "weighted_mae": absolute_sum / error_numel if error_numel else 0.0,
            "weighted_rmse": (
                math.sqrt(square_sum / error_numel) if error_numel else 0.0
            ),
            "max_abs_error": max(
                (entry["max_abs_error"] for entry in compressed), default=0.0
            ),
            "source_weight_bytes": source_bytes,
            "encoded_file_bytes": encoded_bytes,
            "disk_ratio": source_bytes / encoded_bytes,
        },
    )
    state.pop("started_monotonic", None)
    _write_json_atomic(out_dir / _MANIFEST_NAME, state)
    _write_json_atomic(out_dir / _STATE_NAME, state)
    return state


def produce_birkhoff(
    base_path: Path,
    out_dir: Path,
    *,
    settings: BirkhoffSettings = BirkhoffSettings(),
    device: str = "cuda",
    resume: bool = True,
) -> Path:
    """Encode a HF checkpoint into a resumable native Birkhoff artifact."""
    base_path = Path(base_path).resolve()
    out_dir = Path(out_dir).resolve()
    if not base_path.is_dir() or base_path == out_dir:
        raise ConfigError(
            "base_path must be an existing checkpoint distinct from out_dir"
        )
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ConfigError("CUDA was requested but is unavailable")
    out_dir.mkdir(parents=True, exist_ok=True)

    names, source_files = _weight_map(base_path)
    source = _source_description(base_path, source_files)
    state = _load_resume_state(out_dir, source, settings, resume)
    if state.get("complete"):
        print(f"[birkhoff] complete artifact already exists: {out_dir}", flush=True)
        return out_dir
    (out_dir / ".parts").mkdir(exist_ok=True)

    model = _meta_model(base_path)
    state_names, parameter_names, linear_weights = _tensor_plan(model)
    source_keys = _add_tied_aliases(model, state_names, names)
    del model
    if set(state_names) != set(names):
        missing = sorted(set(state_names) - set(names))
        extra = sorted(set(names) - set(state_names))
        raise ConfigError(
            f"source/model tensor mismatch; missing={missing[:3]}, extra={extra[:3]}"
        )
    completed = {entry["name"] for entry in state["tensors"]}
    if completed - set(state_names):
        raise ConfigError("resume state contains tensors absent from the source model")

    encode_module, _, _, _ = upstream_modules()
    aux = {
        "rect_l": torch.tensor([settings.rect_l], dtype=torch.float32),
        "num_inner": torch.tensor(settings.num_inner, dtype=torch.float32),
        "class_max": torch.tensor([settings.class_max], dtype=torch.float32),
        "loss_max": torch.tensor([settings.loss_max], dtype=torch.float32),
        "loss_hope": torch.tensor([settings.loss_hope], dtype=torch.float32),
        "stop_threshold": [
            True,
            torch.tensor([settings.stop_mae], dtype=torch.float32),
        ],
    }

    for index, name in enumerate(state_names):
        if name in completed:
            continue
        started = time.monotonic()
        with safe_open(str(names[name]), framework="pt", device="cpu") as handle:
            original = handle.get_tensor(source_keys[name])
        entry = {
            "name": name,
            "shape": list(original.shape),
            "dtype": _dtype_name(original),
            "numel": original.numel(),
            "linear_weight": name in linear_weights,
            "part": f".parts/{index:06d}.safetensors",
        }
        direct_reason = None
        if name not in parameter_names:
            direct_reason = "tied_alias" if name in linear_weights else "buffer"
        elif original.numel() < 10:
            direct_reason = "small_tensor"

        if direct_reason is not None:
            encoded = _direct_encoding(name, original)
            entry.update(load_type=0, passthrough=direct_reason)
        else:
            kind = "linear" if name in linear_weights else "non-linear"
            encode_input = original.to(device=device, dtype=torch.float32)
            result = encode_module.encode_tensor_torch_version(
                [name, encode_input, kind], aux, device, index
            )
            load_type = int(result["load_type"].item())
            encoded = {
                f"{name}.{suffix}": result[suffix]
                for suffix in _ENCODED_SUFFIXES
                if suffix in result
            }
            entry["load_type"] = load_type
            if load_type == 0:
                entry["mae_fallback"] = True
            else:
                entry.update(_error_entry(original, result["back_tensor"]))
                entry["upstream_mae"] = float(result["mae"])
        _save_tensors_atomic(out_dir / entry["part"], encoded)
        entry["part_bytes"] = (out_dir / entry["part"]).stat().st_size
        entry["seconds"] = time.monotonic() - started
        state["tensors"].append(entry)
        _write_json_atomic(out_dir / _STATE_NAME, state)
        print(
            f"[birkhoff] {index + 1}/{len(state_names)} {name} "
            f"type={entry['load_type']} bytes={entry['part_bytes']} "
            f"seconds={entry['seconds']:.2f}",
            flush=True,
        )
        del original, encoded
        if index % 16 == 0:
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    for filename in _HF_FILES:
        source_path = base_path / filename
        if source_path.exists():
            shutil.copy2(source_path, out_dir / filename)
    _finalize(out_dir, state, source_files)
    print(f"[birkhoff] wrote {out_dir}", flush=True)
    return out_dir
