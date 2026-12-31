# CAMP: Constraint-Aware Multi-Agent Compression

[![arXiv](https://img.shields.io/badge/arXiv-2612.47318-b31b1b.svg)](https://arxiv.org/abs/2612.47318)
[![License](https://img.shields.io/badge/License-Apache_2.0-orange.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](pyproject.toml)
[![GitHub stars](https://img.shields.io/github/stars/WenxiGan/CAMP?style=flat&logo=github)](https://github.com/WenxiGan/CAMP)

Paper: [*Win the Whole, Not Every Individual: Efficient Compression of a Multi-Agent System*](https://arxiv.org/abs/2612.47318).

CAMP compresses a multi-agent workflow as one system. It keeps the graph, prompts,
communication, and execution rules fixed, then jointly selects a model variant for
every node to maximize end-to-end accuracy under a shared GPU-memory budget.
Identical base-model variants share one loaded instance.

This release includes the four-tier CAMP and five-tier CAMP+Birkhoff experiments,
the `target10` workflow, frozen winners, raw reference records, and ArithChain.

## Method

![CAMP method: candidate preparation, constraint-aware joint search, and finalist reevaluation](assets/CAMP_Workflow.png)
[Vector PDF](assets/CAMP_Workflow.pdf)

CAMP has three stages:

1. **Prepare candidates and memory costs.** Each node offers BF16 and compressed
   variants. A lookup table rejects over-budget assignments before workflow execution.
2. **Search complete assignments.** A lightweight MLP learns normalized preference
   ranks of feasible configurations. It guides local and random proposals with
   Softmax sampling; deduplication and caching avoid repeated evaluations.
3. **Reevaluate finalists.** The top three configurations run on fresh execution
   seeds. Near ties favor lower memory, and only frozen choices touch held-out tasks.

## Target workflow and system-level evidence

The `target10` workflow has 10 nodes, 12 edges, and six Qwen2.5 base models from
0.5B to 14B. Every task visits all nodes; reasoning and computation branches share
the final writer. The mathematics suite combines GSM8K and ArithChain.

![The 10-node target10 workflow](assets/fig_target10_workflow.png)
[Vector PDF](assets/fig_target10_workflow.pdf)

**The benchmark measures real collaboration.** On 50 development tasks per dataset,
the BF16 workflow outperforms its largest standalone 14B component. Self-consistency
uses 10 sampled responses to match the workflow's 10 model calls; single-call CoT
hits the 256-token limit in 208 of 300 runs.

| Method | GSM8K (%) ↑ | arithchain (%) ↑ |
|---|---:|---:|
| Single-agent CoT (14B, T=0) | 58.7 [50.7, 66.7] | 20.0 [14.0, 26.7] |
| Single-agent SC (14B, k=10) | <u>74.7</u> [67.3, 81.3] | <u>24.0</u> [17.3, 30.7] |
| All-BF16 (`target10`) | **86.0 ± 4.0** | **36.7 ± 1.2** |
| Δ vs. single-agent CoT | +27.3 | +16.7 |
| Δ vs. single-agent SC | +11.3 | +12.7 |

Single-model rows show 95% confidence intervals; the workflow row shows mean ± SD
across three execution seeds.

**Sensitivity depends on the task.** Across 20 single-node precision changes, the
accuracy shifts on Math and StrategyQA are negatively correlated (Spearman
ρ = −0.543). Node 10 INT4, for example, shifts Math by +4.0 points but StrategyQA
by −14.0 points. A single isolated sensitivity score therefore cannot summarize a
node across tasks.

![Per-node accuracy shifts on Math and StrategyQA at INT4 and INT8](assets/fig_sensitivity_heatmap.png)
[Vector PDF](assets/fig_sensitivity_heatmap.pdf)

**Sensitivity also depends on the other nodes.** Using 4,841 matched pairs from
1,900 distinct evaluations that differ at only one node, mixed-background effects
relative to BF16 backgrounds have median shifts of −2.7, −4.0, and −1.0 points for
BF16→INT8, BF16→INT4, and INT8→INT4. At Node 6, INT8→INT4 changes
accuracy by +4.7 points with a BF16 background but −9.3 points with a mixed
background: a −14.0-point interaction that reverses the preferred precision.

**Even intra-layer sensitivity changes with the environment and role.** In isolation,
Block 4 has the largest loss (−8.0 points); at Node 9, Block 2 instead has the
largest loss (−4.3). The same Block 2 change yields +0.7 at Node 8 and −4.3 at
Node 9, although both nodes use the same 1.5B model.

![INT4 block sensitivity in isolation and at different workflow nodes](assets/fig_block_sensitivity.png)
[Vector PDF](assets/fig_block_sensitivity.pdf)

**A failed agent need not fail the system.** With Node 6 compressed to INT2, its
standalone accuracy falls from 46.7% to 0 of 300 correct answers, while the full
workflow reaches 65.3%, compared with 61.0% using the BF16 fact checker. Node 8
uses a correct parallel-branch calculation to answer the shown example correctly
on all three seeds.

![Node 6 fact-checker failure and workflow-level recovery](assets/CAMP_Node6_CaseStudy.png)
[Vector PDF](assets/CAMP_Node6_CaseStudy.pdf)

## Main held-out results

Each dataset contains 100 test tasks. Values are means over execution seeds;
memory is measured during live shared deployment. Percentages are changes from
All-BF16; **bold** and <u>underlined</u> values mark the best and second-best
results.

| Configuration | VRAM (GiB) ↓ | GSM8K (%) ↑ | arithchain (%) ↑ |
|---|---:|---:|---:|
| All-BF16 | 108.9 | <u>76.6</u> | 40.2 |
| All-INT8 | 68.4 (−37.2%) | <u>76.6</u> | 41.8 |
| All-INT4 | 58.1 (−46.6%) | 68.2 | 32.6 |
| **CAMP (four precisions)** | <u>57.0 (−47.7%)</u> | **77.2** | **49.6** |
| **CAMP (+Birkhoff)** | **55.2 (−49.3%)** | 75.4 | <u>45.8</u> |

The four-tier CAMP winner reaches **63.4% held-out suite accuracy at 57.0 GiB**,
13.0 percentage points above All-INT4 with 1.1 GiB less memory. Adding Birkhoff
reduces memory to **55.2 GiB** while retaining 60.6% suite accuracy.

## Reference results

Archived records for the offline verifier. Development and held-out scores use
separate sets of fresh seeds; held-out suite scores equally weight GSM8K and
ArithChain. Memory is warmed-static usage, so it can differ slightly from the
live deployment figures above.

| Arm | Menu | Search seeds | Memory (GiB) | Development suite | Held-out `test_v2` suite |
|---|---|---|---:|---|---|
| Uniform all-fp | four-tier | n/a | 110.921875 | — | 0.584 ± 0.017 |
| Uniform all-int8 | four-tier | n/a | 68.408203125 | — | 0.592 ± 0.017 |
| Uniform all-int4 | four-tier | n/a | 58.146484375 | — | 0.504 ± 0.022 |
| CAMP 58 GiB (four-tier) | four-tier | 1 (pilot) | 56.994140625 | 0.706 ± 0.027 | 0.634 ± 0.004 |
| CAMP + Birkhoff 58 GiB (five-tier) | five-tier+birkhoff | 3 | 55.20703125 | 0.704 ± 0.027 | 0.606 ± 0.015 |

Search and reevaluation both matter. At 56 GiB, only 89 of the 1,048,576 assignments
are feasible; their development scores range from 0.0% to 68.3% with a 28.7% median,
and only five reach 60%. On fresh seeds, the initial second and third finalists swap
order, supporting CAMP's reserved top-3 reevaluation.

![Exhaustive search at 56 GiB and finalist reevaluation on fresh seeds](assets/fig_ablations_ab.png)
[Vector PDF](assets/fig_ablations_ab.pdf)

The Birkhoff trajectory below shows joint search and finalist selection. Proposal
44 scores slightly higher on reevaluation, but the predefined near-tie rule selects
Proposal 43 because it uses 0.87 GiB less memory.

![Birkhoff search trajectory and fresh-seed finalist selection](assets/fig_trajectory.png)
[Vector PDF](assets/fig_trajectory.pdf)

Run the zero-GPU audit to recompute all table values from `reference/raw/` and
cross-check assignments, hashes, seeds, and memory:

```bash
python scripts/verify_reference_results.py
```

## Install and quick checks

Tested with Python 3.10, PyTorch 2.11.0, vLLM 0.23.0, Transformers 5.12.1,
and Triton 3.6.0.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,gpu,birkhoff]'
pytest -q
python scripts/run_arm.py \
  --config configs/experiments/mock.yaml --mock --runs-root runs/mock
```

For CPU-only mock and reference checks, `pip install -e '.[dev]'` is sufficient;
optional vLLM tests are skipped when its dependencies are absent. The mock checks
search, gating, caching, checkpointing, and validation without measuring accuracy.

## Prepare model weights

Weights are external. Set three roots and prepare the six Qwen2.5 bases and the
variants listed in `configs/precision/registry.yaml`:

```bash
export CAMP_MODELS_ROOT=/absolute/path/to/models
export CAMP_QUANT_ROOT=/absolute/path/to/quantized
export CAMP_BIRKHOFF_ROOT=/absolute/path/to/birkhoff
python scripts/check_setup.py
```

The four tiers are BF16, GPTQ-Int8, AWQ-Int4, and packed W3A16-Int3. To regenerate
INT3 weights, use the isolated `.[quantize]` environment and
`scripts/quantize_int3.py`; the recipe uses 128 development GSM8K calibration
examples, symmetric group-wise quantization with group size 128, and a BF16 LM head.

## Reproduce CAMP

The four-tier arm uses one search seed and 50 evaluations: 47 search evaluations
plus three finalist slots.

```bash
python scripts/run_arm.py \
  --config configs/experiments/camp_58.yaml \
  --gpus 0 --n-workers 8 --runs-root runs/camp_58
```

## Reproduce CAMP + Birkhoff

Clone the exact upstream implementation:

```bash
git clone --branch master \
  https://github.com/Juntongkuki/Birkhoff-Model-Compression \
  external/Birkhoff-Model-Compression
git -C external/Birkhoff-Model-Compression \
  checkout f397b386e11f448dfbb5fd16c152856c1f35a61f
```

Produce and convert each base model. Compressed linear buffers stay packed; dense
passthrough tensors retain their original BF16 storage.

```bash
python scripts/produce_birkhoff.py \
  --base "$CAMP_MODELS_ROOT/Qwen2.5-0.5B-Instruct" \
  --out "$CAMP_BIRKHOFF_ROOT/Qwen2.5-0.5B-Instruct-Birkhoff" \
  --device cuda:0
python scripts/convert_birkhoff_vllm.py \
  "$CAMP_BIRKHOFF_ROOT/Qwen2.5-0.5B-Instruct-Birkhoff" \
  "$CAMP_BIRKHOFF_ROOT/Qwen2.5-0.5B-Instruct-Birkhoff-vLLM-bf16" \
  --device cuda:0
```

Repeat for all six bases, then check paths and run three search seeds with a
150-evaluation total budget:

```bash
python scripts/check_setup.py \
  --registry configs/precision/registry_birkhoff.yaml \
  --physical-table configs/precision/physical_vram_birkhoff.yaml
python scripts/run_arm.py \
  --config configs/experiments/camp_birkhoff.yaml \
  --gpus 0,1 --n-workers 8 --runs-root runs/camp_birkhoff
```

Native Hugging Face checks are available through `scripts/infer_birkhoff.py` and
`scripts/validate_birkhoff.py`. The vLLM plugin supports Qwen2, TP=1, eager mode,
BF16/FP16 activations, and CUDA compute capability 8.0 or newer.

## Held-out evaluation

Search and validation only read development data. The following commands evaluate
frozen configurations on held-out tasks and mark
`data/heldout_status.yaml` as `touched`:

```bash
python scripts/run_final_eval.py \
  --finalists configs/heldout_finalists.json \
  --gpus 0,1 --n-workers 8 \
  --runs-root runs/heldout_records --out runs/heldout
python scripts/run_final_eval.py \
  --finalists configs/heldout_birkhoff_finalists.json \
  --registry-path configs/precision/registry_birkhoff.yaml \
  --gpus 0,1 --n-workers 8 \
  --runs-root runs/birkhoff_heldout_records --out runs/birkhoff_heldout
```

## ArithChain benchmark

The standalone ArithChain v1.1 release under `arithchain/` contains 200 development
and 100 held-out tasks, its deterministic standard-library generator, and checksums:

```bash
cd arithchain
python generate.py --check
sha256sum -c checksums.sha256
```

See `arithchain/README.md` for generation rules. CAMP's evaluation copies are in
`data/search/arithchain.jsonl` and `data/test_v2/arithchain.jsonl`.

## Validation and license

Release checks cover the test suite, mock search, offline reference audits, and a
tiny Qwen2 GPU smoke of Birkhoff production, native HyperLinear generation, and
vLLM generation. Paper-model accuracy results come from the archived original runs.

CAMP code and documentation are released under
[Apache License 2.0](LICENSE). ArithChain is released under
[CC BY 4.0](arithchain/LICENSE). Third-party software, weights, and datasets retain
their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
