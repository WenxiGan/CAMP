#!/usr/bin/env python
"""Compare fixed-prompt generation and logits for base and Birkhoff models."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from masq.models.birkhoff import load_birkhoff_model  # noqa: E402

_PROMPTS = (
    "What is 17+25? Show the result.",
    "Write one sentence about the color of the sky.",
    "Answer yes or no: is 9 a prime number?",
)


def _chat(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def _run_model(
    model, tokenizer, prompts: tuple[str, ...], device: str, new_tokens: int
):
    generations = []
    logits = []
    seconds = []
    for prompt in prompts:
        inputs = tokenizer(_chat(tokenizer, prompt), return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model(**inputs).logits[0].float().cpu()
            started = time.monotonic()
            generated = model.generate(
                **inputs,
                max_new_tokens=new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            seconds.append(time.monotonic() - started)
        response = tokenizer.decode(
            generated[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        generations.append(response)
        logits.append(output)
        del inputs, output, generated
    return generations, logits, seconds


def _logit_metrics(reference: list[torch.Tensor], candidate: list[torch.Tensor]):
    absolute_sum = 0.0
    square_sum = 0.0
    maximum = 0.0
    count = 0
    agreements = 0
    next_agreements = 0
    for base, hyper in zip(reference, candidate, strict=True):
        if base.shape != hyper.shape:
            raise RuntimeError(f"logit shape mismatch: {base.shape} vs {hyper.shape}")
        difference = hyper - base
        absolute = difference.abs()
        absolute_sum += absolute.sum().item()
        square_sum += difference.square().sum().item()
        maximum = max(maximum, absolute.max().item())
        count += base.numel()
        agreements += (base.argmax(dim=-1) == hyper.argmax(dim=-1)).sum().item()
        next_agreements += int(base[-1].argmax() == hyper[-1].argmax())
    return {
        "mae": absolute_sum / count,
        "rmse": (square_sum / count) ** 0.5,
        "max_abs_error": maximum,
        "all_position_top1_agreement": agreements / count * base.shape[-1],
        "next_token_top1_agreement": next_agreements / len(reference),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    manifest = json.loads((args.model / "birkhoff_manifest.json").read_text())
    base_path = args.base or Path(manifest["source"]["base_path"])
    tokenizer = AutoTokenizer.from_pretrained(base_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch.cuda.set_device(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    started = time.monotonic()
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16)
    base.to(args.device).eval()
    base_load_seconds = time.monotonic() - started
    base_allocated = torch.cuda.memory_allocated(args.device)
    base_load_peak = torch.cuda.max_memory_allocated(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    base_outputs = _run_model(
        base, tokenizer, _PROMPTS, args.device, args.max_new_tokens
    )
    base_result = {
        "allocated_after_load_gb": base_allocated / 1e9,
        "peak_during_load_gb": base_load_peak / 1e9,
        "peak_during_generation_gb": (
            torch.cuda.max_memory_allocated(args.device) / 1e9
        ),
        "load_seconds": base_load_seconds,
        "responses": base_outputs[0],
        "generation_seconds": base_outputs[2],
    }
    base_logits = base_outputs[1]
    del base, base_outputs
    gc.collect()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats(args.device)
    started = time.monotonic()
    hyper = load_birkhoff_model(args.model, device=args.device)
    hyper_load_seconds = time.monotonic() - started
    hyper_allocated = torch.cuda.memory_allocated(args.device)
    hyper_load_peak = torch.cuda.max_memory_allocated(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    hyper_outputs = _run_model(
        hyper, tokenizer, _PROMPTS, args.device, args.max_new_tokens
    )
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_path": str(base_path.resolve()),
        "model_path": str(args.model.resolve()),
        "device": args.device,
        "prompts": _PROMPTS,
        "max_new_tokens": args.max_new_tokens,
        "base": base_result,
        "compressed": {
            "allocated_after_load_gb": hyper_allocated / 1e9,
            "peak_during_load_gb": hyper_load_peak / 1e9,
            "peak_during_generation_gb": (
                torch.cuda.max_memory_allocated(args.device) / 1e9
            ),
            "load_seconds": hyper_load_seconds,
            "hyperlinear_layers": hyper.hyperlinear_layer_count,
            "responses": hyper_outputs[0],
            "generation_seconds": hyper_outputs[2],
        },
        "logits": _logit_metrics(base_logits, hyper_outputs[1]),
        "manifest_totals": manifest["totals"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
