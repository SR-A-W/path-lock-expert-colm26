# Path-Lock Expert for Hybrid-Thinking LLMs

> **Anonymous code release for double-blind review.**
> All cluster-specific identifiers (user names, accounts, partitions, HuggingFace handles)
> have been replaced with generic placeholders.

## Overview

This repository contains the reference implementation and training/evaluation pipelines for **Path-Locked Mixture-of-Experts (PLE)**, a method for eliminating reasoning leakage in hybrid-thinking LLMs (models that expose both a `think` mode — full Chain-of-Thought — and a `no_think` mode — direct answer).

**Core idea.** Replace the standard Transformer MLP with a 2-expert MoE. Both experts share the same attention layers. Routing is fully deterministic and sequence-level: expert 0 handles `no_think` tokens, expert 1 handles `think` tokens, selected by the control tokens `/think` and `/no_think` at the start of the user prompt. No learnable router, no soft routing, no routing loss.

**Why this works.** In hybrid-thinking SFT, the two modes compete for the same MLP capacity. Under standard training, the `no_think` mode leaks CoT-style output and inflates length. PLE gives each mode a dedicated parameter subspace, so SFT signals from each mode no longer overwrite one another.

## Quick Start

### 1. Environment

Two conda environments are used (names below are suggestions):

```bash
conda create -n llms python=3.10
conda activate llms
pip install torch==2.4.0 deepspeed accelerate
# Install the training framework — see train/LLaMA-Factory/README.md
# Install the transformers fork (optional for inference) — see src/transformers/README.md
```

```bash
conda create -n evalscope python=3.10
conda activate evalscope
pip install evalscope vllm
# Install SkyThought — see eval/SkyThought/README.md
```

### 2. Download source models

```bash
python -m src.utils.download_source_models
```

Source models land under `./models/source/` (Qwen2.5-7B-Instruct, Qwen3-4B Base/Instruct, LLaMA-3.1-8B, Phi-4-mini).

### 3. Initialize PLE weights from a source model

```bash
python -m src.utils.copy_weights_to_pl_moe \
  --source_model_path ./models/source/Qwen2.5-7B-Instruct \
  --output_path ./models/qwen2.5-7b-PLE-initialized

python -m src.utils.register_control_tokens \
  --model_path ./models/qwen2.5-7b-PLE-initialized
```

The initialization step duplicates the base-model MLP into 2 experts. Control tokens `/think` and `/no_think` are added to the tokenizer with dedicated IDs.

### 4. Train

Main result (Qwen3-4B, PLE, 27k+27k curated corpus):

```bash
llamafactory-cli train train/tasks/qwen3_4b_superior_27k_27k.yaml
```

Naive-mix 140k baseline (Qwen2.5-7B):

```bash
llamafactory-cli train train/tasks/qwen_140k.yaml
```

See `slurm_examples/` for representative SLURM launch scripts. The full set of training configs (50+ yaml files covering all ablations) is under `train/tasks/`.

### 5. Evaluate

```bash
sbatch slurm_examples/eval_all_benchmarks_example.slurm
```

Benchmarks used in the paper: **MATH500**, **AIME24**, **MMLU-STEM**, **GPQA-Diamond**. Evaluation is driven by `evalscope` with the prompt format `"{question}\n...\n/${MODE}"` where `${MODE} ∈ {think, no_think}`.

## Repository Structure

```
.
├── README.md                   ← this file
├── DEVELOPMENT.md              ← developer guide (architecture, conventions)
├── LICENSE                     ← MIT
├── .gitignore
├── .gitmodules                 ← submodule placeholders (see below)
│
├── src/
│   ├── models/                 ← PLE model code (standalone, absolute imports)
│   │   ├── qwen2_pl_moe/
│   │   ├── qwen3_pl_moe/
│   │   ├── llama_pl_moe/
│   │   └── phi4_mini_pl_moe/
│   ├── transformers/           ← submodule placeholder (see README inside)
│   ├── utils/                  ← weight copying, control-token registration
│   └── tests/                  ← pytest suite (architecture, routing, forward-pass)
│
├── train/
│   ├── LLaMA-Factory/          ← submodule placeholder (see README inside)
│   └── tasks/                  ← training YAML configs
│
├── eval/
│   ├── SkyThought/             ← submodule placeholder (see README inside)
│   ├── scripts/                ← evaluation post-processing, table/plot generation
│   └── tables/                 ← LaTeX table stubs
│
├── slurm_examples/             ← 5 representative SLURM scripts (anonymized)
├── plots/                      ← final figures used in the paper (PDF + PNG)
└── scripts/                    ← small inference demos (e.g. think vs no_think)
```

### Submodules

Three submodules have been **removed** from this anonymous snapshot to preserve anonymity (private forks could reveal author identity via GitHub account metadata). Each submodule directory now contains a `README.md` with instructions for restoring from the official upstream:

| Submodule | Official upstream | Purpose |
|-----------|-------------------|---------|
| `src/transformers/` | `huggingface/transformers` v4.56.2 | Modular model development (optional — production code in `src/models/` is standalone) |
| `train/LLaMA-Factory/` | `hiyouga/LLaMA-Factory` | Training framework |
| `eval/SkyThought/` | `NovaSky-AI/SkyThought` | Reasoning-benchmark eval framework |

## Reproducing Each Table / Figure

| Paper element | Script |
|---------------|--------|
| Main results (accuracy + length) table | `eval/scripts/generate_results_xlsx.py` |
| Leakage reduction table | `eval/tables/tab_leakage.tex` (source stub) |
| Main-result accuracy/length plots | `eval/scripts/generate_plots_main_results.py` |
| Base-model ablation plots | `eval/scripts/generate_plots_ablation_base.py` |
| Dataset-size ablation plots | `eval/scripts/generate_plots_ablation_dataset.py` |
| Average output length stats | `eval/scripts/avg_output_length_evalscope.py` |
| Reflective-token stats | `src/utils/eval/reflective_token_stats_evalscope.py` |

Rendered figures used in the paper are under `plots/` (PDF + PNG); table `.tex` stubs are under `eval/tables/`.

## License

MIT. See `LICENSE`.

## Notes for Reviewers

- Some scripts and configs reference absolute paths of the form `./` (relative to repo root). Please ensure you launch all commands from the repo root.
- The full set of training datasets (`./train/data/*.jsonl`) is not included in this anonymous snapshot (it is generated from public sources; see `src/utils/` and `src/datasets/` for generation scripts). A subset of the filtering / curation pipeline is included so that the "superior-reasoning" corpus can be regenerated.
- Model checkpoints are not uploaded. Reviewers can reproduce the initialization step (~5 min) and then launch Stage 2 from any of the yaml configs.
