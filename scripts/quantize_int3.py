#!/usr/bin/env python
"""Produce one real W3A16 GPTQ checkpoint for the four-tier experiment.

The recipe matches the released INT3 artifacts: compressed-tensors,
group_size=128, symmetric weights, no activation ordering, lm_head excluded,
and 128 calibration examples from the development GSM8K split.

Usage:
    python scripts/quantize_int3.py /path/to/base /path/to/output
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="source BF16 model directory")
    parser.add_argument("output", help="new output directory")
    parser.add_argument("--num-samples", type=int, default=128)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="cuda"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    rows = []
    with (ROOT / "data/search/gsm8k.jsonl").open() as handle:
        for index, line in enumerate(handle):
            if index >= args.num_samples:
                break
            example = json.loads(line)
            rows.append({"text": example["prompt"] + "\n" + example["answer"]})
    dataset = Dataset.from_list(rows)
    dataset = dataset.map(
        lambda example: tokenizer(example["text"]), remove_columns=["text"]
    )
    recipe = GPTQModifier(
        targets="Linear",
        scheme="W3A16",
        ignore=["lm_head"],
        actorder=None,
    )

    print(
        f"Producing real INT3 weights from {args.model} with "
        f"{args.num_samples} development calibration examples.",
        flush=True,
    )
    oneshot(
        model=model,
        dataset=dataset,
        recipe=recipe,
        max_seq_length=1024,
        num_calibration_samples=args.num_samples,
        output_dir=args.output,
    )
    tokenizer.save_pretrained(args.output)
    print(f"Saved to {args.output}")
    print(f"GPU peak: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
