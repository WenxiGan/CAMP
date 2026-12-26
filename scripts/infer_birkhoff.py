#!/usr/bin/env python
"""Generate text with a native Birkhoff HF + HyperLinear/Triton checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from masq.models.birkhoff import load_birkhoff_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.set_device(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_birkhoff_model(args.model, device=args.device)
    try:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except (AttributeError, ValueError):
        prompt = args.prompt
    inputs = tokenizer(prompt, return_tensors="pt").to(args.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(
        output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    result = {
        "model": str(args.model.resolve()),
        "prompt": args.prompt,
        "response": response,
        "new_tokens": int(output.shape[1] - inputs["input_ids"].shape[1]),
        "hyperlinear_layers": model.hyperlinear_layer_count,
        "cuda_memory_allocated_gb": torch.cuda.memory_allocated(args.device) / 1e9,
        "cuda_peak_memory_gb": torch.cuda.max_memory_allocated(args.device) / 1e9,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="", flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
