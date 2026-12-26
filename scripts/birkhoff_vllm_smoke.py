#!/usr/bin/env python
"""Smoke-test full Qwen Birkhoff generation through the vLLM plugin."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
import triton  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

PROMPTS = (
    "What is 17 + 25 * 3? Answer with the final number.",
    "Write one short sentence about model compression.",
)


def main() -> None:
    """Start an eager TP=1 engine with fixed KV memory and save raw outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dir",
        type=Path,
        nargs="?",
        default=Path("birkhoff/Qwen2.5-7B-Instruct-Birkhoff-vLLM-bf16"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/birkhoff_vllm_smoke.json"),
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite evidence: {args.output}")

    started = time.monotonic()
    llm = LLM(
        model=str(args.model_dir.resolve()),
        quantization="birkhoff",
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        max_model_len=4096,
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.20,
        kv_cache_memory_bytes=2 * 1024**3,
        seed=165,
    )
    load_seconds = time.monotonic() - started
    params = SamplingParams(temperature=0.0, max_tokens=16, seed=165)
    generated = llm.generate(list(PROMPTS), params)
    rows = [
        {
            "prompt": prompt,
            "text": result.outputs[0].text,
            "token_ids": list(result.outputs[0].token_ids),
            "finish_reason": result.outputs[0].finish_reason,
        }
        for prompt, result in zip(PROMPTS, generated, strict=True)
    ]
    result = {
        "operation": "birkhoff-vllm-full-smoke",
        "created_at_unix": time.time(),
        "model_dir": str(args.model_dir.resolve()),
        "load_seconds": load_seconds,
        "runtime": {
            "quantization": "birkhoff",
            "dtype": "bfloat16",
            "tensor_parallel_size": 1,
            "enforce_eager": True,
            "max_model_len": 4096,
            "max_num_seqs": 8,
            "max_num_batched_tokens": 2048,
            "gpu_memory_utilization": 0.20,
            "kv_cache_memory_bytes": 2 * 1024**3,
        },
        "versions": {"torch": torch.__version__, "triton": triton.__version__},
        "outputs": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
