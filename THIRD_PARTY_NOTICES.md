# Third-Party Notices

The original CAMP code and documentation in this repository are licensed under
Apache License 2.0; see `LICENSE`. The materials below retain their own terms.

## Compression and runtime software

- **Birkhoff hyper-compression**: third-party method and implementation from
  `Juntongkuki/Birkhoff-Model-Compression`, pinned to commit
  `f397b386e11f448dfbb5fd16c152856c1f35a61f` and licensed under Apache-2.0.
  The upstream license text is preserved at
  `licenses/Birkhoff-Model-Compression.LICENSE.upstream`.
  This repository loads the pinned upstream compression modules and provides
  integration code in `src/masq/produce/birkhoff.py`,
  `src/masq/models/birkhoff.py`, and `src/masq/models/vllm_birkhoff/`.
- **GPTQ, AWQ, GPTQModel, llmcompressor, and compressed-tensors**: borrowed
  quantization methods and software used to prepare the INT8/INT4/INT3 tiers.
  Their distributions and generated artifacts remain subject to their respective
  upstream licenses.
- **vLLM, PyTorch, Transformers, Triton, Accelerate, Safetensors, and Hugging
  Face Datasets**: runtime dependencies installed separately from their own
  distributions under their respective licenses.

## Model weights and datasets

- **Qwen2.5 weights**: base, official quantized, and derived compressed weights
  are not redistributed here. Each checkpoint remains subject to the license
  supplied with that Qwen release.
- **GSM8K**: `data/*/gsm8k.jsonl` derives from `openai/gsm8k` and remains subject
  to the original GSM8K dataset terms.
- **ArithChain**: `arithchain/` contains the standalone ArithChain v1.1
  benchmark, generator, data, and checksums. Its data and generator are released
  under Creative Commons Attribution 4.0 International (CC BY 4.0); see
  `arithchain/LICENSE`. Copies used by CAMP evaluation are in
  `data/*/arithchain.jsonl`. Retain attribution when redistributing or using them.
- **Python dependencies**: every installed package retains its own license.
