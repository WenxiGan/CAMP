#!/usr/bin/env python
"""Convert a native Birkhoff artifact to the vLLM-plugin checkpoint layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from masq._birkhoff_vendor import UPSTREAM_COMMIT, upstream_modules  # noqa: E402
from masq.models.birkhoff import _original_dtypes  # noqa: E402
from masq.models.vllm_birkhoff.loader import (  # noqa: E402
    convert_tensor_dict,
)

HF_AUX_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
)


def sha256(path: Path) -> str:
    """Hash a large artifact without reading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    """Decode only the container format; compressed linear buffers stay packed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output}")
    manifest_path = source / "birkhoff_manifest.json"
    hyper_path = source / "hyper_model.safetensors"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != "birkhoff-packed-safetensors-v1":
        raise ValueError(f"unsupported source format: {manifest.get('format')}")
    if sha256(hyper_path) != manifest["hyper_model_sha256"]:
        raise ValueError("source hyper_model.safetensors checksum mismatch")

    layer_names = [record["name"] for record in manifest["tensors"]]
    lm_head_compressed = next(
        record["load_type"] == 2
        for record in manifest["tensors"]
        if record["name"] == "lm_head.weight"
    )
    _, decode_module, _, _ = upstream_modules()
    with torch.cuda.device(args.device):
        decoded = decode_module.decompress_params(
            layer_names, str(hyper_path), "hyper_op", args.device
        )
    # Match the HF loader and the manifest: dense passthrough tensors must
    # retain their original BF16 storage instead of the decoder's FP32.
    # This reduces disk/I/O only; vLLM already downcast them at load time.
    for name, dtype_name in _original_dtypes(source).items():
        if name in decoded and str(decoded[name].dtype) != f"torch.{dtype_name}":
            decoded[name] = decoded[name].to(getattr(torch, dtype_name))
    converted = convert_tensor_dict(
        decoded, lm_head_compressed=lm_head_compressed
    )
    del decoded

    output.mkdir(parents=True)
    for name in HF_AUX_FILES:
        path = source / name
        if path.is_file():
            shutil.copy2(path, output / name)
    config = json.loads((source / "config.json").read_text())
    quant_config = {
        "quant_method": "birkhoff",
        "format_version": 1,
        "upstream_commit": UPSTREAM_COMMIT,
        "lm_head_compressed": lm_head_compressed,
    }
    config["quantization_config"] = quant_config
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "birkhoff_config.json").write_text(
        json.dumps(quant_config, indent=2) + "\n"
    )

    model_path = output / "model.safetensors"
    save_file(
        {name: tensor.contiguous() for name, tensor in converted.items()},
        str(model_path),
        metadata={"format": "pt"},
    )
    report = {
        "operation": "birkhoff-vllm-conversion",
        "created_at_unix": time.time(),
        "source": str(source),
        "source_sha256": manifest["hyper_model_sha256"],
        "output": str(output),
        "output_sha256": sha256(model_path),
        "upstream_commit": UPSTREAM_COMMIT,
        "decoded_tensor_records": len(layer_names),
        "converted_tensors": len(converted),
        "model_bytes": model_path.stat().st_size,
        "dense_projection_expansion": False,
        "dense_passthrough_storage": "manifest_original_dtype",
        "lm_head_compressed": lm_head_compressed,
    }
    (output / "conversion_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
